import numpy as np
import pytest

from pvlib.iam import convert

THETA = np.arange(0.0, 91.0)  # documented sum: theta = 0, 1, ..., 90


def ashrae_eq(theta, b):
    theta = np.asarray(theta, dtype=float)
    iam = 1.0 - b * (1.0 / np.cos(np.radians(theta)) - 1.0)
    return np.where(theta >= 90, 0.0, np.clip(iam, 0.0, None))


def martin_ruiz_eq(theta, a_r):
    theta = np.asarray(theta, dtype=float)
    iam = ((1.0 - np.exp(-np.cos(np.radians(theta)) / a_r))
           / (1.0 - np.exp(-1.0 / a_r)))
    return np.where(theta >= 90, 0.0, iam)


def physical_eq(theta, n, K, L):
    theta = np.asarray(theta, dtype=float)
    t = np.radians(np.where(theta == 0, 1.0, theta))  # dummy value at 0
    r = np.arcsin(np.sin(t) / n)
    rs = np.sin(r - t) ** 2 / np.sin(r + t) ** 2
    rp = np.tan(r - t) ** 2 / np.tan(r + t) ** 2
    tau = np.exp(-K * L / np.cos(r)) * (1.0 - 0.5 * (rs + rp))
    tau0 = np.exp(-K * L) * (1.0 - ((n - 1.0) / (n + 1.0)) ** 2)
    iam = np.where(theta == 0, 1.0, tau / tau0)
    return np.where(theta >= 90, 0.0, iam)


def default_weight(theta):
    return 1.0 - np.sin(np.radians(theta))


def objective(source, target, weight=default_weight):
    return np.sum(weight(THETA) * np.abs(source - target), axis=-1)


def best_1d(source, model, lo, hi, weight=default_weight):
    grid = np.linspace(lo, hi, 6001)
    values = [objective(source, model(THETA, p), weight) for p in grid]
    i = int(np.argmin(values))
    return grid[i], values[i]


def best_physical(source):
    KL = np.linspace(0.0, 0.2, 201)[:, None]
    return min(
        np.min(objective(source, physical_eq(THETA, n, KL, 1.0)))
        for n in np.linspace(1.001, 2.0, 201)
    )


def test_same_model_ashrae_recovers_b():
    result = convert("ashrae", {"b": 0.05}, "ashrae")
    assert set(result) == {"b"}
    # source equals target only at b = 0.05, where the documented sum is 0
    assert result["b"] == pytest.approx(0.05, abs=1e-3)


def test_same_model_martin_ruiz_recovers_a_r():
    result = convert("martin_ruiz", {"a_r": 0.16}, "martin_ruiz")
    assert set(result) == {"a_r"}
    # sum is 0 at a_r = 0.16
    assert result["a_r"] == pytest.approx(0.16, abs=2e-3)


def test_same_model_physical_recovers_curve():
    params = {"n": 1.526, "K": 4.0, "L": 0.002}
    result = convert("physical", params, "physical")
    assert set(result) == {"n", "K", "L"}
    # sum is 0 when the curves coincide; only the curve is compared
    np.testing.assert_allclose(
        physical_eq(THETA[:81], **result),
        physical_eq(THETA[:81], **params), atol=0.01)


def test_single_angle_weight_martin_ruiz_to_ashrae():
    def weight(aoi):
        return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)

    result = convert("martin_ruiz", {"a_r": 0.16}, "ashrae", weight=weight)
    # IAM_mr(60) = (1 - exp(-0.5/0.16)) / (1 - exp(-1/0.16))
    #            = (1 - 0.043937) / (1 - 0.0019305) = 0.957912
    # ashrae(60) = 1 - b*(1/0.5 - 1) = 1 - b, so b = 0.042088
    assert result["b"] == pytest.approx(0.042088, abs=5e-4)


def test_single_angle_weight_ashrae_to_martin_ruiz():
    def weight(aoi):
        return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)

    result = convert("ashrae", {"b": 0.05}, "martin_ruiz", weight=weight)
    # ashrae(60) = 1 - 0.05*(2 - 1) = 0.95; martin_ruiz(60) must equal it
    assert martin_ruiz_eq(60.0, result["a_r"]) == pytest.approx(0.95, abs=5e-4)


@pytest.mark.parametrize("source_name, params, source_eq, target_name, key, "
                         "target_eq, lo, hi", [
    ("ashrae", {"b": 0.05}, ashrae_eq,
     "martin_ruiz", "a_r", martin_ruiz_eq, 0.02, 0.6),
    ("martin_ruiz", {"a_r": 0.16}, martin_ruiz_eq,
     "ashrae", "b", ashrae_eq, 0.0, 0.3),
    ("physical", {"n": 1.526, "K": 4.0, "L": 0.002}, physical_eq,
     "ashrae", "b", ashrae_eq, 0.0, 0.3),
    ("physical", {"n": 1.526, "K": 4.0, "L": 0.002}, physical_eq,
     "martin_ruiz", "a_r", martin_ruiz_eq, 0.02, 0.6),
])
def test_one_parameter_target_minimizes_documented_sum(
        source_name, params, source_eq, target_name, key, target_eq, lo, hi):
    result = convert(source_name, params, target_name)
    assert set(result) == {key}
    source = source_eq(THETA, **params)
    _, best = best_1d(source, target_eq, lo, hi)
    got = objective(source, target_eq(THETA, result[key]))
    # minimum found by dense search of the documented sum
    assert got <= best * 1.005 + 1e-4


def test_constant_float_weight_minimizes_unweighted_sum():
    def weight(aoi):
        return 1.0

    result = convert("martin_ruiz", {"a_r": 0.16}, "ashrae", weight=weight)
    source = martin_ruiz_eq(THETA, 0.16)
    _, best = best_1d(source, ashrae_eq, 0.0, 0.3, weight)
    got = objective(source, ashrae_eq(THETA, result["b"]), weight)
    # sum of 1.0 * |source - target| over the 91 angles
    assert got <= best * 1.005 + 1e-4


@pytest.mark.parametrize("source_name, params, source_eq", [
    ("martin_ruiz", {"a_r": 0.16}, martin_ruiz_eq),
    ("ashrae", {"b": 0.05}, ashrae_eq),
])
def test_physical_target_free_n_minimizes_documented_sum(
        source_name, params, source_eq):
    result = convert(source_name, params, "physical", fix_n=False)
    assert set(result) == {"n", "K", "L"}
    source = source_eq(THETA, **params)
    got = objective(source, physical_eq(THETA, **result))
    # minimum over n in [1.001, 2], K*L in [0, 0.2]
    assert got <= best_physical(source) * 1.02 + 1e-3


def test_physical_target_fixed_n_is_optimal_in_KL():
    result = convert("ashrae", {"b": 0.05}, "physical", fix_n=True)
    assert set(result) == {"n", "K", "L"}
    source = ashrae_eq(THETA, 0.05)
    got = objective(source, physical_eq(THETA, **result))
    KL = np.linspace(0.0, 1.0, 5001)[:, None]
    # with n held at the returned value, K*L must still minimize the sum
    best = np.min(objective(source, physical_eq(THETA, result["n"], KL, 1.0)))
    assert got <= best * 1.02 + 1e-3

# LOOKS WRONG: fix_n=True is said to give the physical model the ASHRAE x-intercept, but I expect this to be impossible: ASHRAE with b > 0 reaches zero at acos(b/(1+b)) < 90 deg, while the physical equations with n > 1 stay positive until 90 deg.
# LOOKS WRONG: fixing n is said to improve the fit, but minimizing the same sum with n held fixed cannot reach a lower value than minimizing with n free, so at most it could help the numerical optimizer.

# NOT SETTLED: the physical IAM depends on K and L only through K*L, so which of K or L should be held fixed, and at what value, when physical is the target?
