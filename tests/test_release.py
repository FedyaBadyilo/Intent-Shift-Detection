import pyarrow.parquet as pq
import pytest

from intent_shift.export import export
from intent_shift.release import SPLITS, build, partition, split_for
from intent_shift.schema import SHIFT, binary_target


def row(uid, key, split="train", label="CONTINUE", index=2):
    target = binary_target(label)
    return dict(
        source="multiwoz" if split else "wildchat",
        source_split=split,
        dialogue_id=uid,
        dialogue_group=uid,
        input_group=key,
        message_index=index,
        user_turn=1 + index // 2,
        transition_type=label,
        shift=SHIFT[label],
        target=target,
        eligible_binary=target is not None,
        annotation_status="ok",
        valid_prefix=True,
        language_review=False,
    )


def test_whole_dialogue_removed_for_overlap_with_test():
    rows = [
        row("A", "shared"),
        row("A", "later", index=4),
        row("B", "shared", "test"),
        row("C", "other") | {"dialogue_group": "B"},
        row("D", "safe"),
    ]
    parts, counts = partition(rows)
    assert parts["train"] == [rows[4]]
    assert parts["test"] == [rows[2]]
    assert counts == {"cross_split_dialogue_rows": 2, "duplicate_dialogue_rows": 1}
    assert partition(rows[::-1]) == (parts, counts)


def test_same_split_duplicate_and_conflict():
    rows = [
        row("A", "copy"),
        row("B", "copy"),
        row("B", "conflict", index=4),
        row("C", "conflict", label="CLARIFY"),
        row("C", "ok", label="AMBIGUOUS", index=4),
        row("D", "broken") | {"valid_prefix": False},
        row("E", "missing") | {"annotation_status": "missing"},
    ]
    parts, counts = partition(rows)
    assert parts["train"] == [rows[0], rows[4]]
    assert counts == {
        "duplicate_input_rows": 1,
        "conflicting_input_rows": 2,
        "missing_or_invalid": 2,
    }


def test_inconsistent_target_rejected():
    with pytest.raises(ValueError, match="Inconsistent label"):
        partition([row("A", "a", label="START") | {"eligible_binary": True}])


def test_split_policy():
    keys = [str(n) for n in range(500)]
    assert {split_for("wildchat", None, k) for k in keys} == set(SPLITS)
    assert {split_for("multiwoz", "dev", k) for k in keys} == {"validation", "calibration"}
    with pytest.raises(ValueError):
        split_for("multiwoz", None, "group")


def test_build_roundtrip(tmp_path):
    wc, mw, output = tmp_path / "wc.parquet", tmp_path / "mw.parquet", tmp_path / "data"
    export([row(str(n), str(n), None) for n in range(500)], wc)
    export([row("A", "first", "test")], mw)
    build(wc, mw, output)
    data = [pq.read_table(output / f"{s}.parquet") for s in SPLITS]
    assert sum(map(len, data)) == 501
    assert "A" in data[0]["dialogue_id"].to_pylist()
    with pytest.raises(FileExistsError):
        build(wc, mw, output)
