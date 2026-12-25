import pytest

from src.trading.connectors.robinhood.mcp import RobinhoodShapeError, funding_ceiling


def test_empty_reply_raises_shape_error():
    # No balances at all, so every required input is missing.
    with pytest.raises(RobinhoodShapeError):
        funding_ceiling({})


def test_reply_with_empty_data_raises_shape_error():
    # A wrapper with nothing in it still supplies no balances.
    with pytest.raises(RobinhoodShapeError):
        funding_ceiling({"data": {}})


def test_reply_with_only_unrelated_field_raises_shape_error():
    # A field that is not a balance cannot stand in for the missing inputs.
    with pytest.raises(RobinhoodShapeError):
        funding_ceiling({"unrelated_test_field": "100.00"})


# LOOKS WRONG: the summary names two limits ("both equity and unleveraged buying power") but Returns says "all three constraints"; I would expect the counts to match or the third limit to be named.

# NOT SETTLED: the reply's field names and nesting are not given, so no returned value or nonpositive-input case is tested here; what exact keys and layout does `envelope` have?
# NOT SETTLED: the third constraint is not identified; is it the USD mandate, cash, or another balance, and where is it read from?
