import numpy as np
import pytest

from backend.services.options import csp_collateral_native


# The documentation does not name the dictionary keys. "strike", "contracts" and
# "multiplier" are taken from the formula. The fields that mark the position as a
# CSP or a covered call ("strategy", "option_type", "side") are assumptions.
# A failure caused by different key names does not show that the arithmetic is wrong.
def _csp(strike, contracts, multiplier):
    return {
        "strategy": "CSP",
        "option_type": "put",
        "side": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def _covered_call(strike, contracts, multiplier):
    return {
        "strategy": "CC",
        "option_type": "call",
        "side": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def test_single_contract_standard_multiplier():
    result = csp_collateral_native(_csp(50.0, 1, 100))
    assert result == pytest.approx(5000.0)  # 50 * 1 * 100 = 5000


def test_multiple_contracts():
    result = csp_collateral_native(_csp(45.0, 3, 100))
    assert result == pytest.approx(13500.0)  # 45 * 3 * 100 = 13500


def test_fractional_strike():
    result = csp_collateral_native(_csp(12.5, 4, 100))
    assert result == pytest.approx(5000.0)  # 12.5 * 4 * 100 = 5000


def test_non_standard_multiplier_is_used():
    result = csp_collateral_native(_csp(200.0, 2, 10))
    assert result == pytest.approx(4000.0)  # 200 * 2 * 10 = 4000


def test_large_position():
    result = csp_collateral_native(_csp(1234.5, 250, 100))
    assert result == pytest.approx(30862500.0)  # 1234.5 * 250 * 100 = 30862500


@pytest.mark.parametrize(
    "strike, contracts, multiplier, expected",
    [
        (1.0, 1, 100, 100.0),       # 1 * 1 * 100 = 100
        (7.25, 8, 100, 5800.0),     # 7.25 * 8 * 100 = 5800
        (99.99, 1, 100, 9999.0),    # 99.99 * 1 * 100 = 9999
        (30.0, 5, 1000, 150000.0),  # 30 * 5 * 1000 = 150000
    ],
)
def test_product_of_strike_contracts_multiplier(strike, contracts, multiplier, expected):
    result = csp_collateral_native(_csp(strike, contracts, multiplier))
    assert result == pytest.approx(expected)


def test_scales_linearly_with_contracts():
    one = csp_collateral_native(_csp(80.0, 1, 100))  # 80 * 1 * 100 = 8000
    six = csp_collateral_native(_csp(80.0, 6, 100))  # 80 * 6 * 100 = 48000
    assert one == pytest.approx(8000.0)
    assert six == pytest.approx(48000.0)
    assert np.isclose(six / one, 6.0)  # 48000 / 8000 = 6


def test_covered_call_returns_none():
    assert csp_collateral_native(_covered_call(50.0, 1, 100)) is None


def test_input_dict_is_not_needed_to_change_between_calls():
    contract = _csp(60.0, 2, 100)
    first = csp_collateral_native(contract)
    second = csp_collateral_native(contract)
    assert first == pytest.approx(12000.0)  # 60 * 2 * 100 = 12000
    assert second == pytest.approx(12000.0)  # same input, same 12000


# NOT SETTLED: the dictionary keys and the values that identify a CSP are not documented, so which fields must the contract carry, and is the multiplier defaulted when absent?
# NOT SETTLED: the sign convention for short positions is not stated, so if contracts is negative, should the collateral be returned as a positive amount?
