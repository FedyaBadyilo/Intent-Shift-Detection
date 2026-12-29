import json
from dataclasses import replace
from io import StringIO

import httpx
import pytest

from intent_shift.annotation import AnnotationError, Annotator
from intent_shift.batch import annotate_corpus, run, successes
from intent_shift.corpus import Dialogue, Message, multiwoz
from intent_shift.schema import SHIFT, Annotation, binary_target

BASE_URL = "https://example.test/v1"
MODEL = "test-model"
DIALOGUE = Dialogue(
    "multiwoz:A.json",
    "dev",
    (
        Message("user", "Привет"),
        Message("assistant", "Здравствуйте"),
        Message("user", "Найди поезд"),
        Message("assistant", "Будущий ответ"),
    ),
)
FIRST, SECOND = DIALOGUE.jobs()
ANSWER = dict(
    transition_type="START",
    shift=None,
    domain="unknown",
    context_relevant=None,
    previous_intent=None,
    current_intent=None,
    reason="Первый запрос",
)


def reply(answer=ANSWER):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
            "usage": {"prompt_tokens": 70, "completion_tokens": 4},
        },
    )


@pytest.fixture(autouse=True)
def no_delay(monkeypatch):
    monkeypatch.setattr("intent_shift.annotation.time.sleep", lambda _: None)


@pytest.mark.parametrize("label", list(SHIFT))
def test_projection(label):
    a = Annotation(**dict(ANSWER, transition_type=label, shift=SHIFT[label]))
    expected = (
        None
        if label in ("START", "AMBIGUOUS")
        else int(label in ("NEW_RELATED", "NEW_UNRELATED", "RETURN", "ADD_GOAL"))
    )
    assert binary_target(a.transition_type) == expected


@pytest.mark.parametrize(
    "patch",
    [
        dict(transition_type="IGNORE"),
        dict(shift=1),
        dict(context_relevant=1),
        dict(reason="  "),
        dict(transition_type="REFINE", shift=False),
        dict(domain="unknown_domain"),
        dict(current_intent=2),
    ],
)
def test_bad_answer(patch):
    with pytest.raises(ValueError):
        Annotation(**(ANSWER | patch))


def test_first_turn():
    with pytest.raises(ValueError):
        Annotation(**dict(ANSWER, transition_type="SOCIAL")).check_turn(1)
    Annotation(**ANSWER).check_turn(2)


def test_load_and_prefix(tmp_path):
    turns = [
        {"speaker": "USER" if m.role == "user" else "SYSTEM", "utterance": m.content}
        for m in DIALOGUE.messages
    ]
    f = tmp_path / "dev_dialogues_001_ru.json"
    f.write_text(json.dumps([{"dialogue_id": "A.json", "turns": turns}]))
    assert list(multiwoz(tmp_path)) == [DIALOGUE]
    assert "Будущий ответ" not in SECOND.text()
    assert "Найди поезд" not in FIRST.text()


@pytest.mark.parametrize(
    "broken", [Message("assistant", ""), Message("bad", "text"), Message("user", "повтор")]
)
def test_local_structure(broken):
    d = replace(DIALOGUE, messages=(DIALOGUE.messages[0], broken, *DIALOGUE.messages[1:]))
    jobs = list(d.jobs())
    assert jobs[0].valid_prefix and not jobs[-1].valid_prefix


def test_resume_and_model_isolation(tmp_path):
    output = tmp_path / "new.jsonl"
    base = tmp_path / "base.jsonl"
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return reply()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        a = Annotator(client, MODEL, BASE_URL)
        base.write_text(json.dumps(a.annotate(FIRST)) + "\n")
        args = ([DIALOGUE], "multiwoz", a, output)
        assert annotate_corpus(*args, base=base, dry_run=True) == {"pending": 1}
        assert annotate_corpus(*args, base=base) == {"ok": 1}
        assert annotate_corpus(*args, base=base) == {}
        assert "Будущий ответ" not in calls[-1]["messages"][0]["content"]
        with pytest.raises(ValueError, match="Different"):
            annotate_corpus(
                [DIALOGUE], "multiwoz", Annotator(client, "other", BASE_URL), output, base=base
            )
        assert len(calls) == 2
        assert set(successes([base, output], "multiwoz")) == {FIRST.key, SECOND.key}


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404])
def test_stop(code):
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(code, text="sensitive"))
    ) as client:
        with pytest.raises(AnnotationError, match=str(code)) as e:
            run([FIRST, SECOND], Annotator(client, MODEL, BASE_URL), StringIO(), 1)
        assert "sensitive" not in str(e.value)


def test_retry():
    responses = iter([httpx.Response(429), reply(dict(ANSWER, shift=1)), reply()])
    with httpx.Client(transport=httpx.MockTransport(lambda req: next(responses))) as client:
        row = Annotator(client, MODEL, BASE_URL).annotate(FIRST)
        assert row["attempts"] == 3 and row["status"] == "ok"


def test_invalid_and_retry_after_restart(tmp_path):
    path = tmp_path / "out.jsonl"
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply({}))) as client:
        result = annotate_corpus(
            [DIALOGUE], "multiwoz", Annotator(client, MODEL, BASE_URL), path, limit=1
        )
        assert result == {"invalid_response": 1}
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply())) as client:
        assert annotate_corpus(
            [DIALOGUE], "multiwoz", Annotator(client, MODEL, BASE_URL), path
        ) == {"ok": 2}


def test_merge(tmp_path):
    from intent_shift.merge import merge

    p = tmp_path / "base.jsonl"
    out = tmp_path / "combined.jsonl"
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply())) as client:
        row = Annotator(client, MODEL, BASE_URL).annotate(FIRST)
    p.write_text(json.dumps(dict(row, status="invalid_response")) + "\n" + json.dumps(row) + "\n")
    assert merge([p], out, "multiwoz") == 1
    assert json.loads(out.read_text()) == row
    with pytest.raises(ValueError):
        merge([p], p, "multiwoz")


def test_cost_includes_invalid_replies():
    def invalid():
        data = reply({}).json()
        data["usage"]["cost"] = 0.08
        return httpx.Response(200, json=data)

    responses = iter([invalid(), reply()])
    with httpx.Client(transport=httpx.MockTransport(lambda req: next(responses))) as client:
        a = Annotator(client, MODEL, BASE_URL)
        assert "reasoning_effort" not in a.payload(FIRST)
        assert a.annotate(FIRST)["reported_cost"] == 0.08


def test_outage_and_partial_failure(tmp_path):
    def offline(req):
        raise httpx.ConnectTimeout("connection failed")

    with httpx.Client(transport=httpx.MockTransport(offline)) as client:
        a = Annotator(client, MODEL, BASE_URL)
        output = tmp_path / "new.jsonl"
        assert annotate_corpus([DIALOGUE], "multiwoz", a, output) == {"network_error": 2}
        assert not successes([output], "multiwoz")
        with pytest.raises(AnnotationError, match="consecutive"):
            run([FIRST] * 7, a, StringIO(), 1)


def test_openai_compatible_endpoint_and_cache():
    def handler(request):
        assert str(request.url) == BASE_URL + "/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == MODEL
        assert body["reasoning_effort"] == "none"
        return reply()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        a = Annotator(client, MODEL, BASE_URL + "/", reasoning_effort="none")
        assert a.annotate(SECOND)["model"] == MODEL
        assert a.cache_key(SECOND) != Annotator(client, MODEL, BASE_URL).cache_key(SECOND)
        assert a.cache_key(SECOND) != Annotator(
            client, MODEL, BASE_URL + "/other", reasoning_effort="none"
        ).cache_key(SECOND)


def test_dry_run_without_credentials(tmp_path, monkeypatch, capsys):
    from intent_shift.__main__ import main

    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    turns = [{"speaker": "USER", "utterance": "hello"}]
    (tmp_path / "dev_dialogues_001_ru.json").write_text(
        json.dumps([{"dialogue_id": "A", "turns": turns}])
    )
    args = ["intent_shift", "--multiwoz", ".", "--output", "new.jsonl"]
    monkeypatch.setattr("sys.argv", args)
    main()
    assert "pending" in capsys.readouterr().out and not (tmp_path / "new.jsonl").exists()
    monkeypatch.setattr("sys.argv", args + ["--live"])
    with pytest.raises(SystemExit):
        main()


def test_resume_without_trailing_newline(tmp_path):
    p = tmp_path / "delta.jsonl"
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply())) as client:
        a = Annotator(client, MODEL, BASE_URL)
        p.write_text(json.dumps(a.annotate(FIRST)))
        assert annotate_corpus([DIALOGUE], "multiwoz", a, p) == {"ok": 1}
        assert len(successes([p], "multiwoz")) == 2


def test_wrong_turn_or_conflicting_labels(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply())) as client:
        a = Annotator(client, MODEL, BASE_URL)
        row = a.annotate(SECOND)
        path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, transition_type="SOCIAL")))
        with pytest.raises(ValueError, match="Conflicting"):
            successes([path], "multiwoz")
        path.write_text(json.dumps(dict(row, user_turn=4)))
        with pytest.raises(ValueError, match="Turn mismatch"):
            annotate_corpus([DIALOGUE], "multiwoz", a, path, dry_run=True)


def test_format_retry_restates_turn_but_preserves_history():
    calls = []

    def handler(req):
        calls.append(json.loads(req.content)["messages"][0]["content"])
        return reply(dict(ANSWER, context_relevant=False)) if len(calls) == 1 else reply()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        row = Annotator(client, MODEL, BASE_URL).annotate(FIRST)
        assert row["format_retry"] and row["status"] == "ok"
        assert calls[0] != calls[1] and calls[1].endswith(calls[0])
        assert "Найди поезд" not in calls[1]


def test_retry_mode_keeps_matching_completed_turns(tmp_path):
    p = tmp_path / "delta.jsonl"
    with httpx.Client(transport=httpx.MockTransport(lambda req: reply())) as client:
        a = Annotator(client, MODEL, BASE_URL)
        p.write_text(json.dumps(a.annotate(FIRST)) + "\n")
        b = Annotator(client, MODEL, BASE_URL, retry_invalid=True)
        assert annotate_corpus([DIALOGUE], "multiwoz", b, p) == {"ok": 1}
        assert successes([p], "multiwoz")[SECOND.key]["format_retry"]


def test_long_input_limit_is_configurable():
    job = replace(FIRST, messages=(Message("user", "а" * 61_000),))
    with httpx.Client(transport=httpx.MockTransport(lambda request: reply())) as client:
        reviewer = Annotator(client, MODEL, BASE_URL)
        assert reviewer.annotate(job)["status"] == "too_long"
        assert replace(reviewer, max_input_chars=180_000).annotate(job)["status"] == "ok"
