import pytest

from backend.services.matching import MatchPolicy


@pytest.mark.parametrize("class_tol", [0.005, 0.02, 0.25])
def test_default_policy_keeps_class_tolerance(class_tol):
    # No policy value, so the class tolerance is unchanged.
    assert MatchPolicy().amount_tol(class_tol) == pytest.approx(class_tol)


def test_explicit_none_keeps_class_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=None)
    # None means no policy value: 0.03
    assert policy.amount_tol(0.03) == pytest.approx(0.03)


def test_stricter_policy_lowers_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.01)
    # min(0.01, 0.05) = 0.01
    assert policy.amount_tol(0.05) == pytest.approx(0.01)


def test_looser_policy_cannot_raise_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.10)
    # min(0.10, 0.02) = 0.02
    assert policy.amount_tol(0.02) == pytest.approx(0.02)


def test_policy_equal_to_class_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.02)
    # min(0.02, 0.02) = 0.02
    assert policy.amount_tol(0.02) == pytest.approx(0.02)


def test_zero_policy_tightens_to_exact_match():
    policy = MatchPolicy(amount_tolerance_pct=0.0)
    # min(0.0, 0.05) = 0.0; zero is a value, not the same as None
    assert policy.amount_tol(0.05) == pytest.approx(0.0, abs=1e-15)


def test_zero_class_tolerance_cannot_be_widened():
    policy = MatchPolicy(amount_tolerance_pct=0.05)
    # min(0.05, 0.0) = 0.0
    assert policy.amount_tol(0.0) == pytest.approx(0.0, abs=1e-15)


def test_one_policy_applies_separately_to_each_class():
    policy = MatchPolicy(amount_tolerance_pct=0.03)
    # min(0.03, 0.01) = 0.01
    assert policy.amount_tol(0.01) == pytest.approx(0.01)
    # min(0.03, 0.08) = 0.03
    assert policy.amount_tol(0.08) == pytest.approx(0.03)
    # repeated first call: the earlier calls leave no state behind, still 0.01
    assert policy.amount_tol(0.01) == pytest.approx(0.01)


def test_other_knobs_do_not_change_amount_tolerance():
    policy = MatchPolicy(
        max_date_drift_days=0,
        currency_strict=True,
        drift_matching=False,
        blocked_account_ids=frozenset({"account-a"}),
    )
    # amount_tolerance_pct is still None, so the class value 0.04 applies
    assert policy.amount_tol(0.04) == pytest.approx(0.04)


@pytest.mark.parametrize("policy_value", [0.0, 0.001, 0.02, 0.5, 2.0])
@pytest.mark.parametrize("class_tol", [0.0, 0.005, 0.02, 0.5])
def test_result_never_exceeds_class_tolerance(policy_value, class_tol):
    result = MatchPolicy(amount_tolerance_pct=policy_value).amount_tol(class_tol)
    # monotone-tightening: result = min(policy_value, class_tol) <= class_tol
    assert result <= class_tol
    assert result == pytest.approx(min(policy_value, class_tol), abs=1e-15)


# NOT SETTLED: `amount_tolerance_pct` is named as a percentage but is compared by min() with a "relative" class tolerance; is 1% written as 0.01 (assumed by these tests) or as 1.0?
