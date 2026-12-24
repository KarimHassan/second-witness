import numpy as np
import pytest

from pvlib.iam import convert

AOI = np.arange(0, 91, dtype=float)  # documented sum: 0, 1, ..., 90


def ashrae_ref(b):
    # IAM = 1 - b * (1/cos(aoi) - 1), floored at 0, and 0 at 90 degrees
    out = np.zeros_like(AOI)
    m = AOI < 90
    out[m] = 1 - b * (1 / np.cos(np.radians(AOI[m])) - 1)
    return np.clip(out, 0, None)


def martin_ruiz_ref(a_r):
    # IAM = (1 - exp(-cos(aoi)/a_r)) / (1 - exp(-1/a_r)), 0 at 90 degrees
    out = (1 - np.exp(-np.cos(np.radians(AOI)) / a_r)) / (1 - np.exp(-1 / a_r))
    out[AOI >= 90] = 0
    return out


def physical_ref(n, K, L):
    # Snell's law, unpolarized Fresnel reflection and Bouguer absorption,
    # normalized by the value at normal incidence
    out = np.ones_like(AOI)
    t = np.radians(AOI[1:])
    r = np.arcsin(np.sin(t) / n)
    refl = 0.5 * (np.sin(r - t) ** 2 / np.sin(r + t) ** 2
                  + np.tan(r - t) ** 2 / np.tan(r + t) ** 2)
    tau = (1 - refl) * np.exp(-K * L / np.cos(r))
    tau0 = (1 - ((n - 1) / (n + 1)) ** 2) * np.exp(-K * L)
    out[1:] = tau / tau0
    out[AOI >= 90] = 0
    return out


def default_weight(aoi):
    return 1 - np.sin(np.radians(aoi))


def objective(source, target, weight=default_weight):
    return np.sum(weight(AOI) * np.abs(source - target))


def only_60(aoi):
    return np.where(np.isclose(aoi, 60), 1.0, 0.0)


@pytest.mark.parametrize("name, key, value", [
    ("ashrae", "b", 0.05),
    ("martin_ruiz", "a_r", 0.16),
])
def test_same_model_conversion_recovers_parameter(name, key, value):
    # source == target gives a zero objective only at the source parameter
    result = convert(name, {key: value}, name)
    assert set(result) == {key}
    assert result[key] == pytest.approx(value, rel=1e-3)


def test_ashrae_to_martin_ruiz_single_angle_weight():
    # ashrae(60) = 1 - 0.1*(2 - 1) = 0.9
    # martin_ruiz(60) = 1/(1 + x), x = exp(-0.5/a_r)
    # x = 1/0.9 - 1 = 1/9, so a_r = 0.5/ln(9) = 0.5/2.197225 = 0.227560
    result = convert("ashrae", {"b": 0.1}, "martin_ruiz", weight=only_60)
    assert result["a_r"] == pytest.approx(0.227560, rel=1e-3)


def test_martin_ruiz_to_ashrae_single_angle_weight():
    # x = exp(-0.5/0.16) = exp(-3.125) = 0.043937
    # ashrae(60) = 1 - b = 1/(1 + x), so b = x/(1 + x) = 0.042088
    result = convert("martin_ruiz", {"a_r": 0.16}, "ashrae", weight=only_60)
    assert result["b"] == pytest.approx(0.042088, rel=1e-3)


@pytest.mark.parametrize("a_r", [0.12, 0.16, 0.22])
def test_martin_ruiz_to_ashrae_minimizes_documented_objective(a_r):
    source = martin_ruiz_ref(a_r)
    result = convert("martin_ruiz", {"a_r": a_r}, "ashrae")
    best = min(objective(source, ashrae_ref(b))
               for b in np.linspace(0.0, 0.3, 6001))
    assert objective(source, ashrae_ref(result["b"])) <= best * 1.002


@pytest.mark.parametrize("b", [0.03, 0.05, 0.1])
def test_ashrae_to_martin_ruiz_minimizes_documented_objective(b):
    source = ashrae_ref(b)
    result = convert("ashrae", {"b": b}, "martin_ruiz")
    best = min(objective(source, martin_ruiz_ref(a))
               for a in np.linspace(0.05, 0.5, 9001))
    assert objective(source, martin_ruiz_ref(result["a_r"])) <= best * 1.002


def test_physical_to_martin_ruiz_minimizes_documented_objective():
    params = {"n": 1.526, "K": 4.0, "L": 0.002}
    source = physical_ref(**params)
    result = convert("physical", params, "martin_ruiz")
    best = min(objective(source, martin_ruiz_ref(a))
               for a in np.linspace(0.05, 0.5, 9001))
    assert objective(source, martin_ruiz_ref(result["a_r"])) <= best * 1.002


def test_physical_to_ashrae_minimizes_documented_objective():
    params = {"n": 1.526, "K": 4.0, "L": 0.002}
    source = physical_ref(**params)
    result = convert("physical", params, "ashrae")
    best = min(objective(source, ashrae_ref(b))
               for b in np.linspace(0.0, 0.3, 6001))
    assert objective(source, ashrae_ref(result["b"])) <= best * 1.002


def test_scalar_weight_is_accepted_and_used():
    def uniform(aoi):
        return 1.0

    source = martin_ruiz_ref(0.16)
    result = convert("martin_ruiz", {"a_r": 0.16}, "ashrae", weight=uniform)
    # uniform weight: objective is the plain sum of absolute residuals
    best = min(np.sum(np.abs(source - ashrae_ref(b)))
               for b in np.linspace(0.0, 0.3, 6001))
    assert np.sum(np.abs(source - ashrae_ref(result["b"]))) <= best * 1.002


def test_martin_ruiz_to_physical_optimal_in_n():
    source = martin_ruiz_ref(0.16)
    result = convert("martin_ruiz", {"a_r": 0.16}, "physical")
    assert set(result) == {"n", "K", "L"}
    # K and L are held at the returned values; n must still be optimal
    best = min(objective(source, physical_ref(n, result["K"], result["L"]))
               for n in np.linspace(1.01, 2.5, 1491))
    assert objective(source, physical_ref(**result)) <= best * 1.01


def test_ashrae_to_physical_free_n_optimal_in_n():
    source = ashrae_ref(0.05)
    result = convert("ashrae", {"b": 0.05}, "physical", fix_n=False)
    assert set(result) == {"n", "K", "L"}
    best = min(objective(source, physical_ref(n, result["K"], result["L"]))
               for n in np.linspace(1.01, 2.5, 1491))
    assert objective(source, physical_ref(**result)) <= best * 1.01


def test_ashrae_to_physical_fixed_n_returns_physical_parameters():
    result = convert("ashrae", {"b": 0.05}, "physical", fix_n=True)
    assert set(result) == {"n", "K", "L"}
    assert result["n"] > 0
    assert result["K"] >= 0
    assert result["L"] >= 0


# LOOKS WRONG: `fix_n=True` is said to give the physical model the same x-intercept as ASHRAE, but I would expect this to be impossible, since ASHRAE reaches zero at arccos(b/(1+b)) (87.3 deg for b=0.05) while the Fresnel physical model with n>1 reaches zero only at 90 deg.

# NOT SETTLED: the docs do not say which of `n`, `K` and `L` are fitted when the target is `physical`; are all three free, or are some held fixed, and at what values?
