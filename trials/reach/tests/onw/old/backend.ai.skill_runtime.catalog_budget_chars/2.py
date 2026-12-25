import pytest

from backend.ai.skill_runtime import catalog_budget_chars

# The documented rule is: chars = 2% * context_window_tokens * 4 chars/token.
# No context window is given for any model, so no exact value is asserted.

MODELS = ["gpt-5", "gpt-5-codex", "unrecognised-model-for-test"]


@pytest.mark.parametrize("model", MODELS)
def test_returns_integer_character_count(model):
    result = catalog_budget_chars(model)
    assert isinstance(result, int)
    assert not isinstance(result, bool)


@pytest.mark.parametrize("model", MODELS)
def test_budget_is_positive(model):
    # 2% * (a positive token window) * 4 > 0
    assert catalog_budget_chars(model) > 0


@pytest.mark.parametrize("model", MODELS)
def test_omitted_base_url_equals_empty_string(model):
    # The signature gives base_url the default ''
    assert catalog_budget_chars(model) == catalog_budget_chars(model, base_url="")


@pytest.mark.parametrize("model", MODELS)
def test_same_inputs_give_same_budget(model):
    first = catalog_budget_chars(model, "")
    second = catalog_budget_chars(model, "")
    assert first == second


# NOT SETTLED: the context window behind the 2% is not stated per model or base_url, nor for unknown models; which source and fallback value should be used?
# NOT SETTLED: the rounding order is not stated; should tokens be truncated before multiplying by 4, or only the final character count?
