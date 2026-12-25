import numpy as np
import pytest

from backend.ai.skill_runtime import catalog_budget_chars

# The documented rule is:
#   chars = context_window_tokens * 2% * 4 chars/token = 0.08 * context_window_tokens
# The documentation gives no context window for any model, so no exact
# character count can be derived from it. These tests check only what follows
# from the signature and from a positive share of a model's context window.

MODELS = ["gpt-5", "gpt-5-codex", "gpt-4.1"]


@pytest.mark.parametrize("model", MODELS)
def test_returns_an_integer(model):
    result = catalog_budget_chars(model)
    assert isinstance(result, (int, np.integer))
    assert not isinstance(result, bool)


@pytest.mark.parametrize("model", MODELS)
def test_budget_is_positive(model):
    # positive window * 0.02 * 4 > 0
    assert catalog_budget_chars(model) > 0


@pytest.mark.parametrize("model", MODELS)
def test_omitted_base_url_matches_empty_string(model):
    # The signature gives base_url the default ''.
    assert catalog_budget_chars(model) == catalog_budget_chars(model, base_url="")


@pytest.mark.parametrize("model", MODELS)
def test_repeated_calls_agree(model):
    first = catalog_budget_chars(model)
    second = catalog_budget_chars(model)
    assert first == second


# NOT SETTLED: the context window behind the 2% is not given per model or base_url, including for unrecognised models. Which lookup and fallback should be used?
# NOT SETTLED: the rounding order is not stated (floor tokens then multiply by 4, or floor 8% of the window). Which one is meant?
