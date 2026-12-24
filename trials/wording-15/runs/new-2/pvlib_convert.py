import numpy as np
import pytest

from pvlib.iam import convert

THETA = np.arange(0.0, 91.0)  # documented summation grid: 0, 1, ..., 90


def default_weight(aoi):
    return 1.0 - np.sin(np.radians(aoi))


def uniform_weight(aoi):
    return np.ones_like(aoi, dtype=float)


def only_60(aoi):
    return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)


def ashrae(aoi, b):
    aoi = np.asarray(aoi, dtype=float)
    c = np.cos(np.radians(aoi))
    iam = 1.0 - b * (1.0 / c - 1.0)
    return np.where(aoi < 90, np.clip(iam, 0.0, None), 0.0)


def martin_ruiz(aoi, a_r):
    aoi = np.asarray(aoi, dtype=float)
    c = np.cos(np.radians(aoi))
    iam = (1.0 - np.exp(-c / a_r)) / (1.0 - np.exp(-1.0 / a_r))
    return np.where(aoi < 90, iam, 0.0)


def physical(aoi, n, K, L):
    aoi = np.asarray(aoi, dtype=float)
    th = np.radians(np.maximum(aoi, 1e-4))  # limit form at normal incidence
    s = np.sin(th) / n
    valid = (s < 1.0) & (aoi < 90)
    thr = np.arcsin(np.where(valid, s, 0.5))
    rs = np.sin(thr - th) ** 2 / np.sin(thr + th) ** 2
    rp = np.tan(thr - th) ** 2 / np.tan(thr + th) ** 2
    tau = np.exp(-K * L / np.cos(thr)) * (1.0 - 0.5 * (rs + rp))
    tau0 = np.exp(-K * L) * (1.0 - ((n - 1.0) / (n + 1.0)) ** 2)
    return np.where(valid, tau / tau0, 0.0)


MODELS = {'ashrae': ashrae, 'martin_ruiz': martin_ruiz, 'physical': physical}
PHYS = {'n': 1.526, 'K': 4.0, 'L': 0.002}


def objective(source_name, source_params, target_name, target_params, weight):
    src = MODELS[source_name](THETA, **source_params)
    tgt = MODELS[target_name](THETA, **target_params)
    return np.sum(weight(THETA) * np.abs(src - tgt))


def best_1d(func, lo, hi):
    for _ in range(5):
        grid = np.linspace(lo, hi, 401)
        values = [func(x) for x in grid]
        i = int(np.argmin(values))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, 400)]
    return min(values)


def best_physical(source_name, source_params, weight):
    src = MODELS[source_name](THETA, **source_params)
    w = weight(THETA)
    n_lo, n_hi, kl_lo, kl_hi = 1.0001, 2.0, 0.0, 0.1
    best = (np.inf, None, None)
    for _ in range(3):
        ns = np.linspace(n_lo, n_hi, 81)
        kls = np.linspace(kl_lo, kl_hi, 81)
        for n in ns:
            for kl in kls:
                val = np.sum(w * np.abs(src - physical(THETA, n, kl, 1.0)))
                if val < best[0]:
                    best = (val, n, kl)
        dn, dkl = ns[1] - ns[0], kls[1] - kls[0]
        n_lo, n_hi = max(best[1] - 2 * dn, 1.0001), best[1] + 2 * dn
        kl_lo, kl_hi = max(best[2] - 2 * dkl, 0.0), best[2] + 2 * dkl
    return best[0]


@pytest.mark.parametrize('source_name, source_params, target_name, keys', [
    ('martin_ruiz', {'a_r': 0.16}, 'ashrae', {'b'}),
    ('ashrae', {'b': 0.05}, 'martin_ruiz', {'a_r'}),
    ('ashrae', {'b': 0.05}, 'physical', {'n', 'K', 'L'}),
])
def test_returned_keys(source_name, source_params, target_name, keys):
    result = convert(source_name, source_params, target_name)
    assert set(result) == keys


@pytest.mark.parametrize('weight', [default_weight, uniform_weight])
@pytest.mark.parametrize('source_name, source_params, target_name, key, hi', [
    ('martin_ruiz', {'a_r': 0.16}, 'ashrae', 'b', 0.5),
    ('ashrae', {'b': 0.05}, 'martin_ruiz', 'a_r', 1.0),
    ('physical', PHYS, 'ashrae', 'b', 0.5),
    ('physical', PHYS, 'martin_ruiz', 'a_r', 1.0),
])
def test_one_parameter_target_minimizes_documented_sum(
        source_name, source_params, target_name, key, hi, weight):
    result = convert(source_name, source_params, target_name,
                     weight=weight, xtol=1e-8)
    achieved = objective(source_name, source_params, target_name,
                         {key: np.squeeze(result[key]).item()}, weight)
    best = best_1d(
        lambda x: objective(source_name, source_params, target_name,
                            {key: x}, weight), 0.001, hi)
    assert achieved <= best * (1 + 1e-3) + 1e-6


def test_default_weight_is_one_minus_sine():
    implicit = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae', xtol=1e-8)
    explicit = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae',
                       weight=default_weight, xtol=1e-8)
    assert np.squeeze(implicit['b']) == pytest.approx(
        np.squeeze(explicit['b']).item(), abs=1e-5)


def test_single_angle_weight_martin_ruiz_to_ashrae():
    result = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae',
                     weight=only_60, xtol=1e-8)
    # IAM_mr(60) = (1-exp(-3.125))/(1-exp(-6.25)) = 1/(1+exp(-3.125))
    #            = 1/1.0439369 = 0.957912
    # ashrae(60) = 1 - b*(2 - 1), so b = 1 - 0.957912 = 0.042088
    assert np.squeeze(result['b']) == pytest.approx(0.042088, abs=1e-4)


def test_single_angle_weight_ashrae_to_martin_ruiz():
    result = convert('ashrae', {'b': 0.05}, 'martin_ruiz',
                     weight=only_60, xtol=1e-8)
    # ashrae(60) = 1 - 0.05 = 0.95 = 1/(1+exp(-1/(2 a_r)))
    # exp(-1/(2 a_r)) = 1/19, so a_r = 1/(2 ln 19) = 1/5.888878 = 0.169812
    assert np.squeeze(result['a_r']) == pytest.approx(0.169812, abs=1e-4)


@pytest.mark.parametrize('name, params, key', [
    ('ashrae', {'b': 0.05}, 'b'),
    ('martin_ruiz', {'a_r': 0.16}, 'a_r'),
])
def test_identity_conversion_recovers_parameter(name, params, key):
    result = convert(name, params, name, xtol=1e-8)
    # source == target gives a sum of zero, the smallest possible
    assert np.squeeze(result[key]) == pytest.approx(params[key], abs=1e-4)


@pytest.mark.parametrize('source_name, source_params, fix_n', [
    ('martin_ruiz', {'a_r': 0.16}, True),
    ('ashrae', {'b': 0.05}, False),
])
def test_physical_target_fits_as_well_as_grid_search(
        source_name, source_params, fix_n):
    result = convert(source_name, source_params, 'physical', fix_n=fix_n)
    params = {k: np.squeeze(v).item() for k, v in result.items()}
    achieved = objective(source_name, source_params, 'physical', params,
                         default_weight)
    best = best_physical(source_name, source_params, default_weight)
    assert achieved <= best * 1.05 + 1e-6


@pytest.mark.parametrize('b, intercept', [
    (0.05, 87.27),  # acos(0.05/1.05) = acos(0.047619) = 87.27 deg
    (0.2, 80.41),   # acos(0.2/1.2) = acos(0.166667) = 80.41 deg
])
def test_fix_n_matches_ashrae_x_intercept(b, intercept):
    result = convert('ashrae', {'b': b}, 'physical', fix_n=True)
    n = np.squeeze(result['n']).item()
    # physical is zero below 90 deg only past asin(n); allow the 1 deg grid
    assert n < 1.0
    assert np.degrees(np.arcsin(n)) == pytest.approx(intercept, abs=1.0)

# NOT SETTLED: K and L affect the physical model only through the product K*L, so many parameter sets give the same minimum; which of K or L should be held fixed, and at what value, when converting to the physical model?
