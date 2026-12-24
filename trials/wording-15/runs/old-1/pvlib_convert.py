import numpy as np
import pytest

from pvlib.iam import convert

AOI = np.arange(0, 91, dtype=float)
KEYS = {"ashrae": {"b"}, "martin_ruiz": {"a_r"}, "physical": {"n", "K", "L"}}
SOURCES = {
    "ashrae": {"b": 0.05},
    "martin_ruiz": {"a_r": 0.16},
    "physical": {"n": 1.526, "K": 4.0, "L": 0.002},
}


def _ashrae(aoi, b):
    c = np.cos(np.radians(aoi))
    iam = 1 - b * (1 / c - 1)
    return np.where(aoi >= 90, 0.0, np.clip(iam, 0, None))


def _martin_ruiz(aoi, a_r):
    c = np.cos(np.radians(aoi))
    iam = (1 - np.exp(-c / a_r)) / (1 - np.exp(-1 / a_r))
    return np.where(aoi >= 90, 0.0, iam)


def _physical(aoi, n, K, L):
    t = np.radians(aoi)
    c = np.cos(t)
    sin_r = np.sin(t) / n
    cr = np.sqrt(np.clip(1 - sin_r**2, 0, None))
    rs = ((c - n * cr) / (c + n * cr)) ** 2
    rp = ((n * c - cr) / (n * c + cr)) ** 2
    with np.errstate(divide="ignore"):
        tau = np.exp(-K * L / cr) * (1 - (rs + rp) / 2)
    tau0 = np.exp(-K * L) * (1 - ((n - 1) / (n + 1)) ** 2)
    return np.where((sin_r >= 1) | (aoi >= 90), 0.0, tau / tau0)


MODELS = {"ashrae": _ashrae, "martin_ruiz": _martin_ruiz, "physical": _physical}


def _curve(name, params):
    return MODELS[name](AOI, **{k: _scalar(v) for k, v in params.items()})


def _scalar(value):
    return float(np.squeeze(value))


def _default_weight(aoi):
    return 1 - np.sin(np.radians(aoi))


def _objective(source, target_curve, weight=_default_weight):
    return np.sum(weight(AOI) * np.abs(source - target_curve))


def _only_60(aoi):
    return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)


@pytest.mark.parametrize("source", list(SOURCES))
@pytest.mark.parametrize("target", list(KEYS))
def test_returns_documented_keys(source, target):
    result = convert(source, SOURCES[source], target)
    assert set(result) == KEYS[target]
    assert all(np.isfinite(_scalar(v)) for v in result.values())


def test_ashrae_to_ashrae_recovers_b():
    # zero residual at every angle only when b equals the source b
    result = convert("ashrae", {"b": 0.05}, "ashrae")
    assert _scalar(result["b"]) == pytest.approx(0.05, abs=1e-3)


def test_martin_ruiz_to_martin_ruiz_recovers_a_r():
    # zero residual at every angle only when a_r equals the source a_r
    result = convert("martin_ruiz", {"a_r": 0.16}, "martin_ruiz")
    assert _scalar(result["a_r"]) == pytest.approx(0.16, abs=1e-3)


def test_physical_to_physical_recovers_curve():
    result = convert("physical", SOURCES["physical"], "physical")
    np.testing.assert_allclose(_curve("physical", result),
                               _curve("physical", SOURCES["physical"]),
                               atol=1e-2)


def test_single_angle_weight_martin_ruiz_to_ashrae():
    # MR(60) = (1 - exp(-0.5/0.16)) / (1 - exp(-1/0.16))
    #        = (1 - 0.043937) / (1 - 0.001930) = 0.957912
    # ASHRAE(60) = 1 - b*(1/0.5 - 1) = 1 - b, so b = 0.042088
    result = convert("martin_ruiz", {"a_r": 0.16}, "ashrae", weight=_only_60)
    assert _scalar(result["b"]) == pytest.approx(0.042088, abs=5e-4)


def test_single_angle_weight_ashrae_to_martin_ruiz():
    # ASHRAE(60) = 1 - 0.05*(2 - 1) = 0.95
    # with x = exp(-0.5/a_r): MR(60) = (1 - x)/(1 - x**2) = 1/(1 + x)
    # x = 1/0.95 - 1 = 1/19, so a_r = 0.5/ln(19) = 0.169812
    result = convert("ashrae", {"b": 0.05}, "martin_ruiz", weight=_only_60)
    assert _scalar(result["a_r"]) == pytest.approx(0.169812, abs=1e-3)


@pytest.mark.parametrize("source, target, key, grid", [
    ("martin_ruiz", "ashrae", "b", np.linspace(0.005, 0.2, 3901)),
    ("physical", "ashrae", "b", np.linspace(0.005, 0.2, 3901)),
    ("ashrae", "martin_ruiz", "a_r", np.linspace(0.05, 0.4, 3501)),
    ("physical", "martin_ruiz", "a_r", np.linspace(0.05, 0.4, 3501)),
])
def test_one_parameter_target_minimizes_documented_objective(
        source, target, key, grid):
    src = _curve(source, SOURCES[source])
    best = min(_objective(src, MODELS[target](AOI, p)) for p in grid)
    result = convert(source, SOURCES[source], target)
    assert _objective(src, _curve(target, result)) <= best * 1.002 + 1e-6


@pytest.mark.parametrize("source", ["ashrae", "martin_ruiz"])
def test_constant_weight_is_honoured(source):
    def ones(aoi):
        return np.ones_like(aoi, dtype=float)

    target = "martin_ruiz" if source == "ashrae" else "ashrae"
    key = "a_r" if target == "martin_ruiz" else "b"
    grid = (np.linspace(0.05, 0.4, 3501) if key == "a_r"
            else np.linspace(0.005, 0.2, 3901))
    src = _curve(source, SOURCES[source])
    best = min(_objective(src, MODELS[target](AOI, p), ones) for p in grid)
    result = convert(source, SOURCES[source], target, weight=ones)
    assert _objective(src, _curve(target, result), ones) <= best * 1.002 + 1e-6


def test_default_weight_is_one_minus_sine():
    default = convert("martin_ruiz", {"a_r": 0.16}, "ashrae")
    explicit = convert("martin_ruiz", {"a_r": 0.16}, "ashrae",
                       weight=_default_weight)
    assert _scalar(default["b"]) == pytest.approx(_scalar(explicit["b"]),
                                                  abs=1e-4)


@pytest.mark.parametrize("b, expected_n", [
    # x-intercept: 1 - b*(1/cos - 1) = 0, so cos = b/(1 + b)
    # physical model reaches zero early at the critical angle, sin = n
    # n = sqrt(1 - (b/(1 + b))**2)
    (0.05, 0.998866),  # sqrt(1 - (1/21)**2) = sqrt(440)/21
    (0.2, 0.986013),   # sqrt(1 - (1/6)**2) = sqrt(35)/6
])
def test_fix_n_matches_ashrae_x_intercept(b, expected_n):
    result = convert("ashrae", {"b": b}, "physical", fix_n=True)
    assert _scalar(result["n"]) == pytest.approx(expected_n, abs=1e-4)


@pytest.mark.parametrize("source, fix_n", [
    ("martin_ruiz", True),
    ("ashrae", False),
])
def test_physical_target_minimizes_documented_objective(source, fix_n):
    src = _curve(source, SOURCES[source])
    # only the product K*L affects the physical model, so fix L = 0.002
    best = min(
        _objective(src, _physical(AOI, n, K, 0.002))
        for n in np.linspace(1.01, 2.0, 199)
        for K in np.linspace(0.0, 40.0, 81)
    )
    result = convert(source, SOURCES[source], "physical", fix_n=fix_n)
    assert _objective(src, _curve("physical", result)) <= best * 1.02 + 1e-6


# LOOKS WRONG: `xtol` is "passed to scipy.optimize.minimize", but I would expect it to be described as a solver option (`options={'xtol': ...}`), because `minimize` has no `xtol` argument and not every method accepts that option.
# LOOKS WRONG: `fix_n=True` "often returns unrealistic values", but I would expect "always" for n when b > 0, because a physical model reaches zero before 90 degrees only if n < 1.

# NOT SETTLED: the physical model depends on K and L only through K*L, so which values of K and L should a conversion to `physical` return?
