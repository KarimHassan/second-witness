import numpy as np
import pytest

from pvlib.iam import convert

AOI = np.arange(0.0, 91.0)  # documented sum: theta = 0, 1, ..., 90


def default_weight(aoi):
    return 1.0 - np.sin(np.radians(aoi))


def ashrae_ref(aoi, b):
    # 1 - b * (1/cos(theta) - 1), limited below at 0, and 0 at 90 deg
    aoi = np.asarray(aoi, dtype=float)
    out = np.zeros_like(aoi)
    m = aoi < 90
    out[m] = 1 - b * (1 / np.cos(np.radians(aoi[m])) - 1)
    return np.clip(out, 0, None)


def martin_ruiz_ref(aoi, a_r):
    # (1 - exp(-cos(theta)/a_r)) / (1 - exp(-1/a_r)), 0 at 90 deg
    aoi = np.asarray(aoi, dtype=float)
    out = (1 - np.exp(-np.cos(np.radians(aoi)) / a_r)) / (1 - np.exp(-1 / a_r))
    return np.where(aoi < 90, out, 0.0)


def physical_ref(aoi, n, K, L):
    # Snell: sin(tr) = sin(t)/n
    # T = exp(-K*L/cos(tr)) * (1 - (rs + rp)/2), IAM = T(t)/T(0)
    # rs = sin^2(tr-t)/sin^2(tr+t), rp = tan^2(tr-t)/tan^2(tr+t)
    # For n < 1, total internal reflection (sin(t) >= n) gives IAM = 0
    aoi = np.asarray(aoi, dtype=float)
    t = np.radians(aoi)
    out = np.zeros_like(t)
    out[aoi == 0] = 1.0
    m = (aoi > 0) & (aoi < 90) & (np.sin(t) / n < 1)
    ti = t[m]
    tr = np.arcsin(np.sin(ti) / n)
    rs = (np.sin(tr - ti) / np.sin(tr + ti)) ** 2
    rp = (np.tan(tr - ti) / np.tan(tr + ti)) ** 2
    t0 = np.exp(-K * L) * (1 - ((n - 1) / (n + 1)) ** 2)
    out[m] = np.exp(-K * L / np.cos(tr)) * (1 - (rs + rp) / 2) / t0
    return out


REF = {
    'ashrae': ashrae_ref,
    'martin_ruiz': martin_ruiz_ref,
    'physical': physical_ref,
}


def objective(source, target, weight=default_weight):
    # documented objective: sum of weight * |source - target|
    return np.sum(weight(AOI) * np.abs(source - target))


@pytest.mark.parametrize('name, params', [
    ('ashrae', {'b': 0.05}),
    ('martin_ruiz', {'a_r': 0.16}),
])
def test_same_model_conversion_recovers_parameter(name, params):
    result = convert(name, params, name)
    key = next(iter(params))
    # source == target gives objective 0, so the input is the minimizer
    assert result[key] == pytest.approx(params[key], abs=1e-3)


@pytest.mark.parametrize('source_name, params, target_name, key, grid', [
    ('martin_ruiz', {'a_r': 0.16}, 'ashrae', 'b',
     np.linspace(0.0, 0.3, 3001)),
    ('physical', {'n': 1.526, 'K': 4.0, 'L': 0.002}, 'ashrae', 'b',
     np.linspace(0.0, 0.3, 3001)),
    ('ashrae', {'b': 0.05}, 'martin_ruiz', 'a_r',
     np.linspace(0.02, 0.5, 4801)),
    ('physical', {'n': 1.526, 'K': 4.0, 'L': 0.002}, 'martin_ruiz', 'a_r',
     np.linspace(0.02, 0.5, 4801)),
])
def test_one_parameter_target_minimizes_objective(
        source_name, params, target_name, key, grid):
    result = convert(source_name, params, target_name)
    assert set(result) == {key}
    source = REF[source_name](AOI, **params)
    # expected minimum: brute force of the documented sum over the grid
    values = [objective(source, REF[target_name](AOI, g)) for g in grid]
    best = np.min(values)
    got = objective(source, REF[target_name](AOI, np.squeeze(result[key])))
    assert got <= best * 1.01 + 1e-4
    assert np.squeeze(result[key]) == pytest.approx(
        grid[np.argmin(values)], abs=3e-3)


def test_custom_weight_single_angle():
    def weight(aoi):
        return np.where(np.isclose(aoi, 60.0), 1.0, 0.0)

    result = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae', weight=weight)
    # only 60 deg counts, and 1/cos(60) - 1 = 1, so b = 1 - IAM_mr(60)
    # IAM_mr(60) = (1 - exp(-3.125)) / (1 - exp(-6.25))
    #            = 0.956063 / 0.998070 = 0.957912
    # b = 1 - 0.957912 = 0.042088
    assert np.squeeze(result['b']) == pytest.approx(0.042088, abs=1e-4)


def test_scalar_weight_is_accepted_and_used():
    def weight(aoi):
        return 1.0

    result = convert('martin_ruiz', {'a_r': 0.16}, 'ashrae', weight=weight)
    source = martin_ruiz_ref(AOI, 0.16)
    grid = np.linspace(0.0, 0.3, 3001)
    # expected minimum: unweighted sum of |source - target| over the grid
    best = min(np.sum(np.abs(source - ashrae_ref(AOI, g))) for g in grid)
    got = np.sum(np.abs(source - ashrae_ref(AOI, np.squeeze(result['b']))))
    assert got <= best * 1.01 + 1e-4


@pytest.mark.parametrize('b', [0.05, 0.1])
def test_ashrae_to_physical_fix_n_matches_x_intercept(b):
    result = convert('ashrae', {'b': b}, 'physical', fix_n=True)
    assert set(result) == {'n', 'K', 'L'}
    # ASHRAE zero: 1 - b*(1/cos(t0) - 1) = 0, so cos(t0) = b/(1 + b)
    # b=0.05: t0 = acos(0.047619) = 87.27 deg
    # b=0.1:  t0 = acos(0.090909) = 84.78 deg
    t0 = np.degrees(np.arccos(b / (1 + b)))
    # physical model with n < 1 reaches zero at asin(n)
    n = np.squeeze(result['n'])
    assert n < 1
    # 1 deg tolerance: the documented sum is on a 1 deg grid
    assert np.degrees(np.arcsin(n)) == pytest.approx(t0, abs=1.0)


def test_ashrae_to_physical_fix_n_minimizes_over_absorption():
    result = convert('ashrae', {'b': 0.05}, 'physical', fix_n=True)
    n, K, L = (np.squeeze(result[k]) for k in ('n', 'K', 'L'))
    assert K * L >= 0
    source = ashrae_ref(AOI, 0.05)
    # expected: no other K*L at this n gives a materially smaller sum
    best = min(objective(source, physical_ref(AOI, n, kl, 1.0))
               for kl in np.linspace(0.0, 0.2, 2001))
    got = objective(source, physical_ref(AOI, n, K, L))
    assert got <= best * 1.05 + 1e-3


@pytest.mark.parametrize('source_name, params, fix_n', [
    ('martin_ruiz', {'a_r': 0.16}, True),
    ('ashrae', {'b': 0.05}, False),
])
def test_physical_target_minimizes_objective(source_name, params, fix_n):
    result = convert(source_name, params, 'physical', fix_n=fix_n)
    assert set(result) == {'n', 'K', 'L'}
    n, K, L = (np.squeeze(result[k]) for k in ('n', 'K', 'L'))
    assert n > 0
    assert K * L >= 0
    source = REF[source_name](AOI, **params)
    # expected: at least as good as a coarse search over n and K*L
    best = min(objective(source, physical_ref(AOI, gn, kl, 1.0))
               for gn in np.linspace(1.01, 2.0, 100)
               for kl in np.linspace(0.0, 0.08, 81))
    got = objective(source, physical_ref(AOI, n, K, L))
    assert got <= best * 1.1 + 1e-3


def test_physical_to_physical_reproduces_curve():
    params = {'n': 1.526, 'K': 4.0, 'L': 0.002}
    result = convert('physical', params, 'physical')
    got = physical_ref(AOI, *(np.squeeze(result[k]) for k in ('n', 'K', 'L')))
    # source == target gives objective 0, so the curves should coincide
    np.testing.assert_allclose(got, physical_ref(AOI, **params), atol=5e-3)


# NOT SETTLED: "same x-intercept" with fix_n=True could mean the analytic ASHRAE zero, acos(b/(1+b)), or a zero taken from the 1-degree grid; which one should fix n?
# NOT SETTLED: the physical IAM depends on K and L only through K*L, so the objective cannot separate them; which K and L should be returned?
