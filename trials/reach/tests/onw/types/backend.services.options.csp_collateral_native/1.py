import pytest

from backend.services.options import csp_collateral_native

# The documentation does not give the dict schema. The keys "strike", "contracts"
# and "multiplier" are taken from the terms of its formula. The descriptive keys
# used to mark the position type are an assumption (see the note at the end).


def _csp(strike, contracts, multiplier):
    return {
        "strategy": "CSP",
        "option_type": "put",
        "type": "put",
        "side": "short",
        "strike": strike,
        "contracts": contracts,
        "multiplier": multiplier,
    }


def test_single_contract_standard_multiplier():
    result = csp_collateral_native(_csp(50.0, 1, 100))
    assert result == pytest.approx(5000.0)  # 50 * 1 * 100 = 5000


def test_multiple_contracts():
    result = csp_collateral_native(_csp(42.0, 7, 100))
    assert result == pytest.approx(29400.0)  # 42 * 7 * 100 = 29400


def test_fractional_strike():
    result = csp_collateral_native(_csp(17.5, 3, 100))
    assert result == pytest.approx(5250.0)  # 17.5 * 3 * 100 = 5250


def test_non_standard_multiplier_is_used():
    result = csp_collateral_native(_csp(250.0, 2, 10))
    assert result == pytest.approx(5000.0)  # 250 * 2 * 10 = 5000


def test_large_position():
    result = csp_collateral_native(_csp(1234.5, 40, 100))
    assert result == pytest.approx(4938000.0)  # 1234.5 * 40 * 100 = 4938000


def test_premium_does_not_reduce_collateral():
    contract = _csp(100.0, 2, 100)
    contract["premium"] = 3.25
    result = csp_collateral_native(contract)
    assert result == pytest.approx(20000.0)  # 100 * 2 * 100 = 20000; premium is not in the formula


def test_covered_call_returns_none():
    contract = {
        "strategy": "CC",
        "option_type": "call",
        "type": "call",
        "side": "short",
        "strike": 50.0,
        "contracts": 1,
        "multiplier": 100,
    }
    assert csp_collateral_native(contract) is None  # covered calls use share collateral


def test_long_put_returns_none():
    contract = {
        "strategy": "long_put",
        "option_type": "put",
        "type": "put",
        "side": "long",
        "strike": 50.0,
        "contracts": 1,
        "multiplier": 100,
    }
    assert csp_collateral_native(contract) is None  # not a short put, so not a CSP


# NOT SETTLED: the dict schema is not given, so which keys and values mark a contract as a CSP, and are the numeric keys exactly "strike", "contracts" and "multiplier"?
# NOT SETTLED: short positions may be stored with negative contract counts and the multiplier may be omitted, so should collateral use the absolute count, and what multiplier applies by default?
