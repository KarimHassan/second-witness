import numpy as np
import pytest

from pvlib.iam import convert

THETA = np.arange(0, 91, dtype=float)


def ashrae(theta, b):
    # 1 - b * (1/cos(theta) - 1), clipped at 0, and 0 at 90 deg and beyond
    theta = np.asarray(theta, dtype=float)
    iam = 1 - b * (1 / np.cos(np.radians(theta)) - 1)
    return np.where(theta >= 90, 0.0, np.maximum(iam, 0.0))


def martin_ruiz(theta, a_r):
    # (1 - exp(-cos(theta)/a_r)) / (1 - exp(-1/a_r)), 0 at 90 deg
    theta = np.asarray(theta, dtype=float)
    iam = (1 - np.exp(-np.cos(np.radians(theta)) / a_r)) / (1 - np.exp(-1 / a_r))
    return np.where(theta >= 90, 0.0, iam)


def physical(theta, n, K, L):
    # Snell refraction, unpolarized Fresnel reflection, Bouguer absorption,
    # normalized to normal incidence
    theta = np.asarray(theta, dtype=float)
    c = np.cos(np.radians(theta))
    cr = np.cos(np.arcsin(np.sin(np.radians(theta)) / n))
    rs = ((c - n * cr) / (c + n * cr)) ** 2
    rp = ((cr - n * c) / (cr + n * c)) ** 2
    tau = np.exp(-K * L / cr) * (1 - (rs + rp) / 2)
    tau0 = np.exp(-K * L) * (1 - ((n - 1) / (n + 1)) ** 2)
    return np.where(theta >= 90, 0.0, tau / tau0)


MODELS = {'ashrae': ashrae, 'martin_ruiz': martin_ruiz, 'physical': physical}


def default_weight(theta):
    return 1 - np.sin(np.radians(theta))


def objective(source, target, weight=default_weight):
    return np.sum(weight(THETA) * np.abs(source - target))


@pytest.mark.parametrize('source_name, params, target_name, key, grid', [
    ('ashrae', {'b': 0.05}, 'martin_ruiz', 'a_r',
     np.linspace(0.05, 0.4, 3501)),
    ('martin_ruiz', {'a_r': 0.16}, 'ashrae', 'b',
     np.linspace(0.0, 0.2, 2001)),
    ('physical', {'n': 1.526, 'K': 4.0, 'L': 0.002}, 'ashrae', 'b',
     np.linspace(0.0, 0.2, 2001)),
    ('physical', {'n': 1.526, 'K': 4.0, 'L': 0.002}, 'martin_ruiz', 'a_r',
     np.linspace(0.05, 0.4, 3501)),
])
def test_one_parameter_target_minimizes_documented_objective(
        source_name, params, target_name, key, grid):
    result = convert(source_name, params, target_name)
    assert set(result) == {key}
    source = MODELS[source_name](THETA, **params)
    model = MODELS[target_name]
    # expected minimum: brute-force search of the documented weighted L1 sum
    best = min(objective(source, model(THETA, p)) for p in grid)
    got = objective(source, model(THETA, result[key]))
    assert got <= best * 1.005 + 1e-4


@pytest.mark.parametrize('source_name, params, kwargs', [
    ('martin_ruiz', {'a_r': 0.16}, {}),
    ('ashrae', {'b': 0.05}, {'fix_n': False}),
])
def test_physical_target_minimizes_documented_objective(
        source_name, params, kwargs):
    result = convert(source_name, params, 'physical', **kwargs)
    assert set(result) == {'n', 'K', 'L'}
    source = MODELS[source_name](THETA, **params)
    # only the product K*L affects the model, so search n and K*L
    best = min(objective(source, physical(THETA, n, kl, 1.0))
               for n in np.linspace(1.05, 2.0, 96)
               for kl in np.linspace(0.0, 0.08, 81))
    got = objective(source, physical(THETA, **result))
    assert got <= best * 1.05 + 0.01


def test_fix_n_true_still_optimizes_absorption():
    params = {'b': 0.05}
    result = convert('ashrae', params, 'physical', fix_n=True)
    assert set(result) == {'n', 'K', 'L'}
    source = ashrae(THETA, **params)
    # with n held at the returned value, K*L should minimize the objective
    best = min(objective(source, physical(THETA, result['n'], kl, 1.0))
               for kl in np.linspace(0.0, 0.08, 801))
    got = objective(source, physical(THETA, **result))
    assert got <= best * 1.05 + 0.01


def only_60(aoi):
    return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)


def test_custom_weight_single_angle_martin_ruiz_to_ashrae():
    result = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae', weight=only_60)
    # ashrae(60) = 1 - b*(2 - 1) = 1 - b
    # martin_ruiz(60) = (1 - exp(-3.125)) / (1 - exp(-6.25))
    #                 = 0.956063 / 0.998070 = 0.957912
    # b = 1 - 0.957912 = 0.042088
    assert result['b'] == pytest.approx(0.042088, abs=1e-4)


def test_custom_weight_single_angle_ashrae_to_martin_ruiz():
    result = convert('ashrae', {'b': 0.042088}, 'martin_ruiz', weight=only_60)
    # ashrae(60) = 1 - 0.042088 = 0.957912, equal to martin_ruiz(60, 0.16)
    assert result['a_r'] == pytest.approx(0.16, abs=1e-4)


def test_uniform_weight_is_used():
    def uniform(aoi):
        return np.ones_like(aoi, dtype=float)

    result = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae', weight=uniform)
    source = martin_ruiz(THETA, 0.16)
    # expected minimum: brute-force search with every weight equal to 1
    best = min(objective(source, ashrae(THETA, b), uniform)
               for b in np.linspace(0.0, 0.2, 2001))
    got = objective(source, ashrae(THETA, result['b']), uniform)
    assert got <= best * 1.005 + 1e-4


# LOOKS WRONG: fix_n=True is said to give the physical model the same x-intercept as ASHRAE, but I expect no such match, since ASHRAE reaches zero at arccos(b/(1+b)) (87.3 deg for b=0.05) while the physical model with n>1 reaches zero only at 90 deg.

# NOT SETTLED: the physical model depends on K and L only through the product K*L, so which L (or K) should a conversion to 'physical' return?
