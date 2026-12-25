import pytest

from src.trading.connectors.robinhood import mcp
from src.trading.connectors.robinhood.mcp import funding_ceiling

# The documentation does not give the envelope's layout or field names, so no
# numeric result can be tested without guessing them. These tests cover only the
# documented rejection of missing inputs.


def test_empty_envelope_is_rejected():
    # No equity or buying power is present, so an input is missing.
    with pytest.raises(mcp.RobinhoodShapeError):
        funding_ceiling({})


def test_envelope_without_any_balance_is_rejected():
    # The only field is unrelated to any balance, so every balance is missing.
    with pytest.raises(mcp.RobinhoodShapeError):
        funding_ceiling({"unrelated_field": "value"})


def test_absent_envelope_is_rejected():
    # None carries no balances, so every input is missing.
    with pytest.raises(mcp.RobinhoodShapeError):
        funding_ceiling(None)


# LOOKS WRONG: "all three constraints" is stated, but only equity and unleveraged buying power are named; I would expect the third to be identified or the count to be two.

# NOT SETTLED: the envelope's layout is unstated; which keys and nesting hold each balance, and in what value types?
# NOT SETTLED: the third constraint is unidentified; is it a cash balance, a mandate limit or something else, and where is it read from?
