import importlib.util
from types import SimpleNamespace

import pytest

from intent_shift.model_input import head_tail, pack_messages


def fake_tokenizer():
    return SimpleNamespace(
        num_special_tokens_to_add=lambda pair: 3 if pair else 2,
        cls_token_id=1000,
        sep_token_id=1001,
    )


def test_protected_context_keeps_previous_user_when_answer_is_long():
    messages = [{"role": role} for role in ["user", "assistant", "user"]]
    tokens = [list(range(10, 30)), list(range(100, 300)), list(range(500, 530))]
    standard, _, audit_standard = pack_messages(fake_tokenizer(), messages, tokens, 64, "standard")
    protected, types, audit = pack_messages(fake_tokenizer(), messages, tokens, 64, "protected")
    assert len(standard) == len(protected) == len(types) == 64
    assert audit_standard["previous_dropped"] and not audit["previous_dropped"]
    assert protected[1:21] == tokens[0]
    assert protected[types.index(1) : -1] == tokens[-1]


def test_current_uses_head_and_tail_and_rejects_first_turn():
    messages = [{"role": "user"}, {"role": "assistant"}, {"role": "user"}]
    tokens = [[10], [50], list(range(100, 200))]
    packed, types, audit = pack_messages(fake_tokenizer(), messages, tokens, 32, "current")
    assert types[:2] == [0, 0]
    assert packed[2:-1] == [*range(100, 115), *range(186, 200)]
    assert audit["current_truncated"]
    assert head_tail([1, 2, 3], 1) == [1]
    with pytest.raises(ValueError, match="non-initial"):
        pack_messages(fake_tokenizer(), messages[-1:], tokens[-1:], 32, "standard")


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="Training extra required")
def test_threshold_ties_are_inclusive_and_match_brute_force():
    from intent_shift.metrics import at_best_threshold, describe

    y = [1, 0, 1, 0, 1, 0, 1, 0]
    scores = [2, 2, 3, 1, 0, -1, 3, 1]
    sources = ["wildchat"] * 4 + ["multiwoz"] * 4
    threshold, best = at_best_threshold(y, scores, sources)
    expected = max((describe(y, scores, sources, t)["s"], t) for t in set(scores))
    assert (best, threshold) == pytest.approx(expected)


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="Training extra required")
def test_temperature_preserves_decisions_when_threshold_is_mapped():
    import numpy as np

    from intent_shift.metrics import fit_temperature, probabilities

    logits = np.array([-4, -2, -1, 0, 1, 2, 4], dtype=float)
    y = [0, 1, 0, 1, 1, 0, 1]
    temperature = fit_temperature(y, logits)
    assert temperature > 0
    assert np.array_equal(
        logits >= 1, probabilities(logits, temperature) >= probabilities(1, temperature)
    )


def test_user_only_ablations_exclude_assistant_tokens():
    roles = ["user", "assistant", "user", "assistant", "user"]
    messages = [{"role": role} for role in roles]
    tokens = [[10], [20], [30], [40], [50]]
    previous, _, _ = pack_messages(fake_tokenizer(), messages, tokens, 64, "previous_user")
    all_users, _, _ = pack_messages(fake_tokenizer(), messages, tokens, 64, "users_only")
    assert previous == [1000, 30, 1001, 50, 1001]
    assert all_users == [1000, 10, 30, 1001, 50, 1001]


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="Training extra required")
def test_single_domain_threshold_uses_only_origin_labels():
    from intent_shift.metrics import at_best_threshold, describe

    y = [1, 0, 1, 0]
    scores = [0.8, 0.6, 0.3, 0.9]
    sources = ["wildchat", "wildchat", "multiwoz", "multiwoz"]
    threshold, objective = at_best_threshold(y, scores, sources, selection_sources=("wildchat",))
    assert threshold == 0.8 and objective == 1
    origin = describe(y[:2], scores[:2], sources[:2], threshold, scores[:2])
    assert origin["s"] == origin["wildchat"]["f1"] == 1
    assert "multiwoz" not in origin


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is None, reason="Training extra required")
def test_selective_confidence_is_relative_to_deployed_threshold():
    import numpy as np

    from intent_shift.selective import confidence, evaluate_selective, freeze_selective

    threshold = 0.8
    p = np.array([0.0, 0.4, 0.8, 0.9, 1.0, 0.82])
    np.testing.assert_allclose(confidence(p, threshold), [1, 0.5, 0, 0.5, 1, 0.1])
    protocol = freeze_selective(p, threshold)
    y = np.array([0, 1, 0, 1, 1, -1])
    sources = np.array(["wildchat", "wildchat", "multiwoz", "multiwoz", "multiwoz", "wildchat"])
    result = evaluate_selective(y, p >= threshold, p, sources, threshold, protocol)
    assert result["by_source"]["all"]["ranked"][0]["error_rate"] == pytest.approx(0.4)
    assert result["distributions"]["ambiguous"]["n"] == 1
