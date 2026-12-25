import pytest

from src.trading.connectors.robinhood.mcp import funding_ceiling

# These tests cover only the rejection of replies with no balances at all.
# They do not verify any returned value, or the nonpositive and unrepresentable cases:
# the documentation does not give the field names needed to build a valid envelope.


@pytest.mark.parametrize(
    "envelope",
    [
        {},  # no balances supplied, so every input is missing -> error
        {"unrelated_field": "100.00"},  # no documented balance supplied -> error
    ],
)
def test_reply_without_balances_raises_shape_error(envelope):
    with pytest.raises(Exception) as excinfo:
        funding_ceiling(envelope)

    # Matched by name because the documentation does not say where the class is defined.
    assert type(excinfo.value).__name__ == "RobinhoodShapeError"


# LOOKS WRONG: the summary bounds by "both equity and unleveraged buying power" but Returns says "all three constraints", so I would expect the third to be named or the count to be two.
# LOOKS WRONG: Returns says "smallest positive balance", which suggests nonpositive balances are skipped, but Raises says a nonpositive input is an error, so "smallest balance, all required positive" would be consistent.

# NOT SETTLED: the envelope layout is not given, so no return value could be tested; what are the exact field paths and value types of each input?
# NOT SETTLED: the third constraint is unnamed; is it total buying power, a mandate amount, or something else?
