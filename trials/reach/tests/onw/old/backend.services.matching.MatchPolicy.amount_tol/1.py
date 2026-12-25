import dataclasses

import numpy as np
import pytest

from backend.services.matching import MatchPolicy


@pytest.mark.parametrize("class_tol", [0.0, 0.005, 0.01, 0.25])
def test_default_policy_returns_class_tolerance(class_tol):
    # No policy value, so the class cap applies unchanged.
    assert MatchPolicy().amount_tol(class_tol) == pytest.approx(class_tol)


def test_tighter_policy_lowers_tolerance():
    # min(0.002, 0.01) = 0.002
    assert MatchPolicy(amount_tolerance_pct=0.002).amount_tol(0.01) == pytest.approx(0.002)


def test_looser_policy_cannot_raise_tolerance():
    # min(0.05, 0.01) = 0.01
    assert MatchPolicy(amount_tolerance_pct=0.05).amount_tol(0.01) == pytest.approx(0.01)


def test_very_large_policy_value_cannot_widen():
    # min(100.0, 0.01) = 0.01
    assert MatchPolicy(amount_tolerance_pct=100.0).amount_tol(0.01) == pytest.approx(0.01)


def test_policy_equal_to_class_tolerance():
    # min(0.01, 0.01) = 0.01
    assert MatchPolicy(amount_tolerance_pct=0.01).amount_tol(0.01) == pytest.approx(0.01)


def test_zero_policy_value_is_the_tightest_setting_not_unset():
    # min(0.0, 0.01) = 0.0
    assert MatchPolicy(amount_tolerance_pct=0.0).amount_tol(0.01) == pytest.approx(0.0)


def test_zero_class_tolerance_cannot_be_widened():
    # min(0.02, 0.0) = 0.0
    assert MatchPolicy(amount_tolerance_pct=0.02).amount_tol(0.0) == pytest.approx(0.0)


def test_result_is_minimum_over_grid_and_never_exceeds_class_tolerance():
    values = np.linspace(0.0, 0.1, 11)
    for policy_value in values:
        policy = MatchPolicy(amount_tolerance_pct=float(policy_value))
        for class_tol in values:
            result = policy.amount_tol(float(class_tol))
            # min(policy_value, class_tol)
            assert result == pytest.approx(min(float(policy_value), float(class_tol)))
            assert result <= class_tol


def test_one_policy_applies_each_class_cap_independently():
    policy = MatchPolicy(amount_tolerance_pct=0.01)
    # min(0.01, 0.05) = 0.01
    assert policy.amount_tol(0.05) == pytest.approx(0.01)
    # min(0.01, 0.002) = 0.002
    assert policy.amount_tol(0.002) == pytest.approx(0.002)
    # min(0.01, 0.05) = 0.01, unaffected by the previous call
    assert policy.amount_tol(0.05) == pytest.approx(0.01)


def test_date_drift_setting_does_not_change_amount_tolerance():
    policy = MatchPolicy(max_date_drift_days=0)
    # amount_tolerance_pct is unset, so the class cap 0.01 applies
    assert policy.amount_tol(0.01) == pytest.approx(0.01)


def test_non_numeric_knobs_do_not_change_amount_tolerance():
    policy = MatchPolicy(
        amount_tolerance_pct=0.003,
        currency_strict=True,
        drift_matching=False,
        blocked_account_ids=frozenset({1, 2}),
    )
    # min(0.003, 0.01) = 0.003
    assert policy.amount_tol(0.01) == pytest.approx(0.003)


def test_call_does_not_mutate_the_frozen_policy():
    policy = MatchPolicy(amount_tolerance_pct=0.05)
    policy.amount_tol(0.01)
    # The stored value stays 0.05 even though the effective value was 0.01
    assert policy.amount_tolerance_pct == 0.05
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.amount_tolerance_pct = 0.5


# LOOKS WRONG: the field is named amount_tolerance_pct but is compared directly by min() with a "relative" tolerance, where I would expect a fraction-named field or a stated division by 100, since a 1 meaning 1% would otherwise be read as 100% and silently fail to tighten.

# NOT SETTLED: the unit of amount_tolerance_pct and class_tol is not stated; does a one percent tolerance get written as 0.01 or as 1?
