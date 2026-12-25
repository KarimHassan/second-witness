import numpy as np
import pytest

from backend.services.matching import MatchPolicy


def test_default_policy_returns_class_tolerance():
    # no policy value, so the class tolerance stands: 0.02
    assert MatchPolicy().amount_tol(0.02) == pytest.approx(0.02)


def test_explicit_none_returns_class_tolerance():
    # None means no policy value, so the class tolerance stands: 0.05
    assert MatchPolicy(amount_tolerance_pct=None).amount_tol(0.05) == pytest.approx(0.05)


def test_stricter_policy_lowers_tolerance():
    # min(0.01, 0.05) = 0.01
    assert MatchPolicy(amount_tolerance_pct=0.01).amount_tol(0.05) == pytest.approx(0.01)


def test_looser_policy_cannot_raise_tolerance():
    # min(0.10, 0.02) = 0.02
    assert MatchPolicy(amount_tolerance_pct=0.10).amount_tol(0.02) == pytest.approx(0.02)


def test_very_large_policy_cannot_widen_tolerance():
    # min(100.0, 0.03) = 0.03
    assert MatchPolicy(amount_tolerance_pct=100.0).amount_tol(0.03) == pytest.approx(0.03)


def test_equal_policy_and_class_tolerance():
    # min(0.02, 0.02) = 0.02
    assert MatchPolicy(amount_tolerance_pct=0.02).amount_tol(0.02) == pytest.approx(0.02)


def test_zero_policy_is_honoured_as_the_tightest_value():
    # min(0.0, 0.05) = 0.0; zero is a value, not the same as None
    assert MatchPolicy(amount_tolerance_pct=0.0).amount_tol(0.05) == pytest.approx(0.0)


def test_zero_class_tolerance_cannot_be_widened():
    # min(0.05, 0.0) = 0.0
    assert MatchPolicy(amount_tolerance_pct=0.05).amount_tol(0.0) == pytest.approx(0.0)


@pytest.mark.parametrize("policy_value", [0.0, 0.001, 0.01, 0.025, 0.5])
def test_result_is_minimum_over_a_grid_of_class_tolerances(policy_value):
    policy = MatchPolicy(amount_tolerance_pct=policy_value)
    for class_tol in np.array([0.0, 0.001, 0.005, 0.02, 0.1, 1.0]):
        # expected = min(policy_value, class_tol)
        expected = np.minimum(policy_value, class_tol)
        assert policy.amount_tol(float(class_tol)) == pytest.approx(float(expected))


def test_one_policy_applies_independently_to_each_class():
    policy = MatchPolicy(amount_tolerance_pct=0.02)
    # min(0.02, 0.05) = 0.02
    assert policy.amount_tol(0.05) == pytest.approx(0.02)
    # min(0.02, 0.01) = 0.01
    assert policy.amount_tol(0.01) == pytest.approx(0.01)
    # repeated first call: min(0.02, 0.05) = 0.02
    assert policy.amount_tol(0.05) == pytest.approx(0.02)


def test_other_knobs_do_not_change_amount_tolerance():
    policy = MatchPolicy(
        max_date_drift_days=0,
        currency_strict=True,
        drift_matching=False,
        blocked_account_ids=frozenset({1}),
    )
    # amount_tolerance_pct is None, so the class tolerance stands: 0.04
    assert policy.amount_tol(0.04) == pytest.approx(0.04)


# LOOKS WRONG: the field is named `amount_tolerance_pct` but is compared directly in min(policy_value, class_cap) with a "relative" tolerance, so I would expect either a fraction-style name or a stated division by 100, because an owner's "1" meaning 1% would otherwise be read as 100% and not tighten a typical class tolerance.
