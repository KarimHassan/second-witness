import pytest

from backend.services.options import csp_collateral_native


# The documentation does not give the dict schema. The factor names in the formula
# are used as keys, and the position is described with common descriptive fields.
def _csp(strike, contracts, multiplier):
    return {
        "strategy": "CSP",
        "type": "put",
        "option_type": "put",
        "side": "short",
        "direction": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def _covered_call(strike, contracts, multiplier):
    return {
        "strategy": "CC",
        "type": "call",
        "option_type": "call",
        "side": "short",
        "direction": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


@pytest.mark.parametrize(
    "strike, contracts, multiplier, expected",
    [
        (50.0, 1, 100, 5000.0),        # 50 × 1 × 100 = 5000
        (50.0, 3, 100, 15000.0),       # 50 × 3 × 100 = 15000
        (172.5, 2, 100, 34500.0),      # 172.5 × 2 × 100 = 34500
        (0.5, 7, 100, 350.0),          # 0.5 × 7 × 100 = 350
        (1234.56, 4, 100, 493824.0),   # 1234.56 × 4 × 100 = 493824
    ],
)
def test_csp_collateral_is_strike_times_contracts_times_multiplier(
    strike, contracts, multiplier, expected
):
    result = csp_collateral_native(_csp(strike, contracts, multiplier))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "multiplier, expected",
    [
        (10, 800.0),      # 40 × 2 × 10 = 800
        (50, 4000.0),     # 40 × 2 × 50 = 4000
        (1000, 80000.0),  # 40 × 2 × 1000 = 80000
    ],
)
def test_csp_collateral_uses_the_contract_multiplier(multiplier, expected):
    result = csp_collateral_native(_csp(40.0, 2, multiplier))
    assert result == pytest.approx(expected)


def test_csp_collateral_scales_linearly_with_contracts():
    one = csp_collateral_native(_csp(25.0, 1, 100))   # 25 × 1 × 100 = 2500
    five = csp_collateral_native(_csp(25.0, 5, 100))  # 25 × 5 × 100 = 12500
    assert one == pytest.approx(2500.0)
    assert five == pytest.approx(12500.0)


def test_covered_call_returns_none():
    assert csp_collateral_native(_covered_call(50.0, 2, 100)) is None


# NOT SETTLED: the documentation does not name the dict keys or the values that mark a contract as a CSP, so which schema should callers use (these tests assume "strike", "contracts", "multiplier" and the descriptive fields above)?
