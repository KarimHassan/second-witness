import pytest

from backend.services.matching import MatchPolicy


@pytest.mark.parametrize("class_tol", [0.0, 0.001, 0.01, 0.05, 0.5])
def test_default_policy_returns_class_tolerance(class_tol):
    # no policy value, so the class cap applies unchanged
    assert MatchPolicy().amount_tol(class_tol) == class_tol


def test_explicit_none_returns_class_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=None)
    # no policy value, so the result is 0.02
    assert policy.amount_tol(0.02) == 0.02


def test_stricter_policy_lowers_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.01)
    # min(0.01, 0.05) = 0.01
    assert policy.amount_tol(0.05) == 0.01


def test_looser_policy_cannot_raise_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.10)
    # min(0.10, 0.02) = 0.02
    assert policy.amount_tol(0.02) == 0.02


def test_equal_policy_and_class_tolerance():
    policy = MatchPolicy(amount_tolerance_pct=0.03)
    # min(0.03, 0.03) = 0.03
    assert policy.amount_tol(0.03) == 0.03


def test_zero_policy_tolerance_is_not_treated_as_unset():
    policy = MatchPolicy(amount_tolerance_pct=0.0)
    # min(0.0, 0.05) = 0.0
    assert policy.amount_tol(0.05) == 0.0


def test_policy_cannot_widen_exact_class():
    policy = MatchPolicy(amount_tolerance_pct=0.05)
    # min(0.05, 0.0) = 0.0
    assert policy.amount_tol(0.0) == 0.0


@pytest.mark.parametrize(
    "policy_tol, class_tol, expected",
    [
        (0.001, 0.002, 0.001),  # min(0.001, 0.002) = 0.001
        (0.002, 0.001, 0.001),  # min(0.002, 0.001) = 0.001
        (0.25, 0.5, 0.25),      # min(0.25, 0.5) = 0.25
        (0.5, 0.25, 0.25),      # min(0.5, 0.25) = 0.25
    ],
)
def test_result_is_minimum_of_policy_and_class(policy_tol, class_tol, expected):
    policy = MatchPolicy(amount_tolerance_pct=policy_tol)
    assert policy.amount_tol(class_tol) == expected


def test_same_policy_is_applied_independently_per_class():
    policy = MatchPolicy(amount_tolerance_pct=0.02)
    # min(0.02, 0.05) = 0.02
    assert policy.amount_tol(0.05) == 0.02
    # min(0.02, 0.01) = 0.01
    assert policy.amount_tol(0.01) == 0.01
    # repeat of the first call: min(0.02, 0.05) = 0.02
    assert policy.amount_tol(0.05) == 0.02


def test_other_knobs_do_not_change_amount_tolerance():
    policy = MatchPolicy(
        max_date_drift_days=0,
        currency_strict=True,
        drift_matching=False,
        blocked_account_ids=frozenset({1}),
    )
    # amount_tolerance_pct is unset, so the class cap 0.04 applies
    assert policy.amount_tol(0.04) == 0.04


# NOT SETTLED: the unit of amount_tolerance_pct is unstated (the name suggests percent, the direct min with a relative class cap suggests a fraction); does 1.0 mean 1% or 100%?
