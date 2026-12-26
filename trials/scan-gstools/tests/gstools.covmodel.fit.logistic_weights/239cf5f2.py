import numpy as np
import pytest

from gstools.covmodel.fit import logistic_weights


def _evaluate(func, points, lower=0.0, upper=10.0):
    """Evaluate at points, with both ends of the data range included."""
    x = np.array([lower, *points, upper], dtype=float)
    return np.asarray(func(x), dtype=float)[1:-1]


def test_returns_callable():
    assert callable(logistic_weights())


def test_output_has_input_shape():
    x = np.linspace(0.0, 10.0, 21)
    assert np.shape(logistic_weights()(x)) == (21,)


def test_values_lie_between_zero_and_one():
    x = np.linspace(0.0, 10.0, 21)
    w = np.asarray(logistic_weights()(x))
    assert np.all(w >= 0.0)
    assert np.all(w <= 1.0)


def test_strictly_monotonic():
    x = np.linspace(0.0, 10.0, 21)
    diff = np.diff(logistic_weights()(x))
    assert np.all(diff > 0) or np.all(diff < 0)


def test_default_midpoint():
    # range = 10 - 0 = 10; midpoint = 0.7 * 10 = 7; sigmoid midpoint = 0.5
    w = _evaluate(logistic_weights(), [7.0])
    assert w[0] == pytest.approx(0.5)


@pytest.mark.parametrize("mean", [0.2, 0.5, 0.9])
def test_custom_midpoint(mean):
    # range = 10; midpoint = mean * 10 (2, 5, 9); value there = 0.5
    w = _evaluate(logistic_weights(mean=mean), [mean * 10.0])
    assert w[0] == pytest.approx(0.5)


def test_midpoint_uses_position_within_offset_range():
    # range = 30 - 10 = 20; midpoint = 10 + 0.7 * 20 = 24
    w = _evaluate(logistic_weights(), [24.0], lower=10.0, upper=30.0)
    assert w[0] == pytest.approx(0.5)


def test_point_symmetry_about_midpoint():
    # midpoint 7; a sigmoid satisfies w(7 - d) + w(7 + d) = 1
    w = _evaluate(logistic_weights(), [5.0, 6.0, 6.5, 7.5, 8.0, 9.0])
    np.testing.assert_allclose(w[:3] + w[:2:-1], np.ones(3))


def test_logit_is_linear_in_x():
    # logistic: ln(w / (1 - w)) = k * (x - x0), so equal steps in x
    # give equal steps in the logit
    w = _evaluate(logistic_weights(), [6.0, 6.5, 7.0, 7.5, 8.0])
    steps = np.diff(np.log(w / (1.0 - w)))
    np.testing.assert_allclose(steps, np.full(4, steps[0]))


@pytest.mark.parametrize(
    "p, mean, upper",
    [(0.1, 0.7, 10.0), (0.2, 0.4, 50.0), (0.05, 0.5, 4.0)],
)
def test_reaches_percentile_p_by_fraction_p_of_range(p, mean, upper):
    # midpoint = mean * upper (7, 20, 2); offset = p * upper (1, 10, 0.2)
    # at midpoint -/+ offset the values are in the lower/upper p
    mid = mean * upper
    offset = p * upper
    w = _evaluate(
        logistic_weights(p=p, mean=mean),
        [mid - offset, mid + offset],
        upper=upper,
    )
    assert np.min(w) <= p + 1e-10
    assert np.max(w) >= 1.0 - p - 1e-10


@pytest.mark.parametrize(
    "p, mean, upper",
    [(0.1, 0.7, 10.0), (0.2, 0.4, 50.0), (0.05, 0.5, 4.0)],
)
def test_not_yet_at_percentile_p_well_inside_transition(p, mean, upper):
    # midpoint = mean * upper (7, 20, 2)
    # offset = p * upper / 4 (0.25, 2.5, 0.05), well inside the transition
    mid = mean * upper
    offset = p * upper / 4.0
    w = _evaluate(
        logistic_weights(p=p, mean=mean),
        [mid - offset, mid + offset],
        upper=upper,
    )
    assert np.all(w > p)
    assert np.all(w < 1.0 - p)


def test_scale_of_data_does_not_change_weights():
    # p and mean are relative to the data range, so x * 100 gives equal weights
    x = np.linspace(0.0, 10.0, 21)
    func = logistic_weights()
    np.testing.assert_allclose(func(100.0 * x), func(x))


def test_defaults_match_documented_values():
    # documented defaults: p = 0.1, mean = 0.7
    x = np.linspace(0.0, 10.0, 21)
    np.testing.assert_allclose(
        logistic_weights()(x), logistic_weights(p=0.1, mean=0.7)(x)
    )


# LOOKS WRONG: `p` and `mean` are described as a "percentage", but I would expect "fraction", since the defaults 0.1 and 0.7 act as 10% and 70% and a caller might otherwise pass 10 or 70.
# NOT SETTLED: direction of the sigmoid: should the weights fall from near 1 at short distances to near 0 at long ones, or rise?
# NOT SETTLED: width of the transition: is the level p (or 1 - p) reached at a distance of p * range from the midpoint, or is p * range the full width between those levels?
