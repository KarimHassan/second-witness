# These tests check only the call contract. They do NOT verify the 2% calculation:
# the documentation does not say how the context window for a model is obtained,
# so no expected number can be derived from it. Passing is not evidence that the
# returned budget is numerically correct.
import pytest

from backend.ai.skill_runtime import catalog_budget_chars

# Made-up name, so that no particular context window is assumed.
MODEL = "example-unlisted-model"


def test_returns_int():
    # Signature: -> int
    assert isinstance(catalog_budget_chars(MODEL), int)


def test_budget_is_positive():
    # 2% of a positive context window * 4 chars/token is greater than 0
    assert catalog_budget_chars(MODEL) > 0


def test_default_base_url_is_empty_string():
    # Signature: base_url: str = '', so both calls have the same inputs
    assert catalog_budget_chars(MODEL) == catalog_budget_chars(MODEL, base_url="")


def test_positional_and_keyword_arguments_agree():
    # Same inputs passed two ways must give the same budget
    assert catalog_budget_chars(MODEL, "") == catalog_budget_chars(model=MODEL, base_url="")


# NOT SETTLED: the documentation gives no source for the context window or fallback for an unknown model. Which window does each model and base_url use, and what budget applies when it is unknown?
# NOT SETTLED: the rounding of a fractional 2% is unstated. Is it floored or rounded, and before or after multiplying by 4?
