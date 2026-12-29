from dataclasses import replace

import pyarrow.parquet as pq
import pytest

from intent_shift.corpus import Dialogue, Message
from intent_shift.export import export, transitions
from intent_shift.inputs import attach_inputs
from intent_shift.quality import language

D = Dialogue(
    "multiwoz:demo",
    "test",
    (Message("user", "Hi"), Message("assistant", "Hi"), Message("user", "???")),
)
LABELS = {
    ("multiwoz:demo", 2): dict(
        transition_type="AMBIGUOUS", user_turn=2, shift=None, reason="secret"
    )
}


def test_ambiguous_kept(tmp_path):
    p = tmp_path / "test.parquet"
    export(transitions([D], LABELS), p)
    rows = pq.read_table(p).to_pylist()
    assert len(rows) == 1
    r = rows[0]
    assert r["transition_type"] == "AMBIGUOUS" and r["target"] is None
    assert not r["eligible_binary"] and r["source_split"] == "test"
    assert not r["language_review"] and "reason" not in r and "messages" not in r


def test_missing_turn_skipped_without_removing_context():
    d = replace(D, messages=D.messages + (Message("assistant", "Ответ"), Message("user", "Дальше")))
    labels = {("multiwoz:demo", 4): dict(transition_type="CONTINUE", user_turn=3, shift=0)}
    (row,) = transitions([d], labels)
    assert row["message_index"] == 4 and row["user_turn"] == 3
    assert row["input_group"] == list(transitions([d], LABELS | labels))[-1]["input_group"]
    changed = replace(d, messages=D.messages[:2] + (Message("user", "Другое"),) + d.messages[3:])
    assert row["input_group"] != next(transitions([changed], labels))["input_group"]


def test_filter_no_future_damage():
    d = replace(D, messages=D.messages + (Message("assistant", ""), Message("user", "ok")))
    a, b = transitions(
        [d],
        {
            ("multiwoz:demo", 2): dict(transition_type="CANCEL", user_turn=2, shift=None),
            ("multiwoz:demo", 3): dict(transition_type="CONTINUE", user_turn=3, shift=0),
        },
    )
    assert a["eligible_binary"] and a["target"] == 0 and not b["valid_prefix"]
    assert a["input_group"] == next(transitions([D], LABELS))["input_group"]


def test_wildchat_code():
    text = (
        "Расскажи пожалуйста, как можно улучшить этот код на языке программирования питон?\n```\n"
        + "hello world " * 300
        + "\n```"
    )
    d = Dialogue(
        "wildchat:a",
        None,
        (Message("user", text), Message("assistant", "да"), Message("user", "Ещё?")),
    )
    assert language(d) == "ru"
    assert d.messages[0].content == text
    assert language(D) is None
    assert language(replace(D, dialogue_id="wildchat:a")) == "unknown"


def test_attach_only_matching_prefixes():

    d = replace(D, messages=D.messages + (Message("assistant", "future"),))
    rows = list(transitions([D], LABELS))
    ((job, row),) = attach_inputs([d], rows)
    assert job.messages == D.messages and row == rows[0]
    with pytest.raises(ValueError, match="Duplicate annotation"):
        list(attach_inputs([d], rows * 2))
    with pytest.raises(ValueError, match="Missing source inputs"):
        list(attach_inputs([], rows))
    with pytest.raises(ValueError, match="Source input mismatch"):
        list(attach_inputs([d], [row | {"input_group": "wrong"}]))
