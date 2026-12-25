import pytest

from src.trading.connectors.robinhood.mcp import funding_ceiling


# The documentation does not name the envelope's fields or their nesting, so no
# valid account reply can be built from it. Only the "missing input" behavior
# is tested here. These tests are NOT evidence that the returned value is right.


def _assert_shape_error(envelope):
    # The exception's module is not documented, so it is matched by class name.
    with pytest.raises(Exception) as excinfo:
        funding_ceiling(envelope)
    names = [cls.__name__ for cls in type(excinfo.value).__mro__]
    assert "RobinhoodShapeError" in names


def test_empty_reply_raises_shape_error():
    # No balances at all: every required input is missing.
    _assert_shape_error({})


def test_reply_with_only_unrelated_field_raises_shape_error():
    # A placeholder field supplies none of the required balances.
    _assert_shape_error({"unrelated_placeholder_field": "100.00"})


def test_returned_minimum_is_not_verified():
    pytest.skip(
        "Returned value untested: the documentation does not give the "
        "envelope's field names, nesting, or all three constraints."
    )


# LOOKS WRONG: "both equity and unleveraged buying power" names two limits, but Returns says "all three constraints"; expected the third to be named (perhaps total buying power or the mandate itself).

# NOT SETTLED: the envelope's layout is undocumented; which keys and nesting hold each balance, and are the values strings or numbers?
# NOT SETTLED: the third constraint is unnamed; what is it, and where does its value come from?
