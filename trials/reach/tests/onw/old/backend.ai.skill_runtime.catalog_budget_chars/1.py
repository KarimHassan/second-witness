import pytest

from backend.ai.skill_runtime import catalog_budget_chars

# The documentation gives: budget_chars = 2% * (a token count) * 4 chars/token.
# It does not say which token count, or how to obtain it for a model, so no
# exact numeric value can be derived. Only the stated properties are tested.

MODELS = ["gpt-5-codex", "gpt-5"]


@pytest.mark.parametrize("model", MODELS)
def test_returns_integer_character_count(model):
    result = catalog_budget_chars(model)
    # The signature states an int; bool is not a character count.
    assert isinstance(result, int)
    assert not isinstance(result, bool)


@pytest.mark.parametrize("model", MODELS)
def test_budget_is_positive_for_ordinary_model(model):
    # 2% * a positive token count * 4 chars/token is greater than 0.
    assert catalog_budget_chars(model) > 0


@pytest.mark.parametrize("model", MODELS)
def test_omitted_base_url_matches_empty_string(model):
    # The signature gives base_url the default ''.
    assert catalog_budget_chars(model) == catalog_budget_chars(model, base_url="")


# NOT SETTLED: "2% metadata budget" does not name its base or how it is found for a model and base_url; is it 2% of the full context window, the usable input window, or another limit, and what applies when that limit is unknown?
# NOT SETTLED: The rounding is unstated; should the result be truncated in tokens before multiplying by 4, or only after computing the character count?
