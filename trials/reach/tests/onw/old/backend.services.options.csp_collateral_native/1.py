import numpy as np
import pytest

from backend.services.options import csp_collateral_native

# The documentation does not give the dict schema. The keys "strike",
# "contracts" and "multiplier" are taken from the formula's terms. The
# strategy, option type and side fields are assumptions describing the position.


def make_csp(strike, contracts, multiplier):
    return {
        "strategy": "CSP",
        "option_type": "put",
        "side": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def make_covered_call(strike, contracts, multiplier):
    return {
        "strategy": "CC",
        "option_type": "call",
        "side": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def test_single_contract_collateral():
    result = csp_collateral_native(make_csp(50.0, 1, 100))
    # 50 * 1 * 100 = 5000
    assert result == pytest.approx(5000.0)


def test_multiple_contracts_collateral():
    result = csp_collateral_native(make_csp(45.0, 3, 100))
    # 45 * 3 * 100 = 13500
    assert result == pytest.approx(13500.0)


def test_fractional_strike_collateral():
    result = csp_collateral_native(make_csp(12.5, 4, 100))
    # 12.5 * 4 * 100 = 5000
    assert result == pytest.approx(5000.0)


def test_non_default_multiplier_is_used():
    result = csp_collateral_native(make_csp(200.0, 2, 10))
    # 200 * 2 * 10 = 4000
    assert result == pytest.approx(4000.0)


def test_large_multiplier_is_used():
    result = csp_collateral_native(make_csp(7.25, 5, 1000))
    # 7.25 * 5 * 1000 = 36250
    assert result == pytest.approx(36250.0)


@pytest.mark.parametrize(
    "strike, contracts, multiplier, expected",
    [
        (100.0, 1, 100, 10000.0),  # 100 * 1 * 100 = 10000
        (33.33, 3, 100, 9999.0),  # 33.33 * 3 * 100 = 9999
        (0.5, 20, 100, 1000.0),  # 0.5 * 20 * 100 = 1000
        (1500.0, 7, 50, 525000.0),  # 1500 * 7 * 50 = 525000
    ],
)
def test_collateral_is_product_of_three_terms(strike, contracts, multiplier, expected):
    result = csp_collateral_native(make_csp(strike, contracts, multiplier))
    assert np.isclose(result, expected)


def test_covered_call_returns_none():
    assert csp_collateral_native(make_covered_call(50.0, 1, 100)) is None


def test_covered_call_with_other_size_returns_none():
    assert csp_collateral_native(make_covered_call(125.0, 8, 10)) is None


# NOT SETTLED: the contract dict's keys, the values that mark a CSP, and any default multiplier are not documented, so which schema should callers and these tests use?
# NOT SETTLED: the sign of "contracts" for a short position is not stated, so if it is stored as negative, should collateral still be returned as positive?
