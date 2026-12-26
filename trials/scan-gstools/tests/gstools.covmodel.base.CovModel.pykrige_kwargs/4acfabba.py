import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class Expo(CovModel):
    """Exponential correlation, so that every expected value is known."""

    def cor(self, h):
        return np.exp(-np.asarray(h, dtype=float))


PTS_2D = np.array(
    [[0.0, 0.0], [3.0, 0.5], [1.0, 2.5], [-2.0, 1.0], [0.5, -2.0], [2.0, 2.0]]
)
PTS_3D = np.array(
    [
        [0.0, 0.0, 0.0],
        [3.0, 0.5, 1.0],
        [1.0, 2.5, -1.0],
        [-2.0, 1.0, 0.5],
        [0.5, -2.0, 2.0],
        [2.0, 2.0, 1.5],
        [-1.0, -1.0, -2.0],
    ]
)
VALS = np.array([1.0, -0.5, 2.0, 0.3, -1.2, 0.8, 1.7])
TARGETS_2D = np.array([[1.0, 1.0], [-1.0, -0.5], [2.5, -1.0]])
TARGETS_3D = np.array([[1.0, 1.0, 0.5], [-1.0, -0.5, 1.0], [2.0, -1.0, -0.5]])


def run_pykrige(model, pts, vals, targets):
    """Ordinary kriging by pykrige, configured only by pykrige_kwargs."""
    pytest.importorskip("pykrige")
    if pts.shape[1] == 2:
        from pykrige.ok import OrdinaryKriging as Routine
    else:
        from pykrige.ok3d import OrdinaryKriging3D as Routine
    krige = Routine(*pts.T, vals, **model.pykrige_kwargs)
    field, variance = krige.execute("points", *targets.T)
    return np.asarray(field), np.asarray(variance)


def reference_kriging(model, pts, vals, targets):
    """Ordinary kriging solved directly with the model's spatial variogram."""
    n = len(pts)
    mat = np.ones((n + 1, n + 1))
    mat[-1, -1] = 0.0
    for i in range(n):
        mat[i, :n] = model.vario_spatial((pts - pts[i]).T)
        mat[i, i] = 0.0
    field, variance = [], []
    for target in targets:
        rhs = np.ones(n + 1)
        rhs[:n] = model.vario_spatial((pts - target).T)
        sol = np.linalg.solve(mat, rhs)
        field.append(sol[:n] @ vals)
        variance.append(sol @ rhs)
    return np.array(field), np.array(variance)


def assert_matches_model(model, pts, targets):
    vals = VALS[: len(pts)]
    field, variance = run_pykrige(model, pts, vals, targets)
    exp_field, exp_variance = reference_kriging(model, pts, vals, targets)
    np.testing.assert_allclose(field, exp_field, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(variance, exp_variance, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_returns_keyword_dictionary(dim):
    kwargs = Expo(dim=dim, rescale=1.0).pykrige_kwargs
    assert isinstance(kwargs, dict)
    assert kwargs
    assert all(isinstance(key, str) for key in kwargs)


def test_isotropic_2d_hand_computed_values():
    model = Expo(dim=2, var=1.5, len_scale=2.0, nugget=0.25, rescale=1.0)
    pts = np.array([[0.0, 0.0], [4.0, 0.0]])
    field, variance = run_pykrige(
        model, pts, np.array([1.0, 3.0]), np.array([[2.0, 0.0]])
    )
    # symmetric weights 0.5 each: (1 + 3) / 2 = 2
    np.testing.assert_allclose(field, [2.0])
    # g(r) = 0.25 + 1.5 * (1 - exp(-r / 2))
    g2 = 0.25 + 1.5 * (1 - np.exp(-1.0))
    g4 = 0.25 + 1.5 * (1 - np.exp(-2.0))
    # variance = 2 * g(2) - g(4) / 2
    np.testing.assert_allclose(variance, [2 * g2 - g4 / 2])


def test_anisotropic_2d_hand_computed_values():
    # len_x = 2, len_y = 2 * 0.5 = 1
    model = Expo(dim=2, var=1.5, len_scale=2.0, anis=0.5, rescale=1.0)
    pts = np.array([[0.0, -1.0], [0.0, 1.0]])
    field, variance = run_pykrige(
        model, pts, np.array([1.0, 3.0]), np.array([[0.0, 0.0]])
    )
    # symmetric weights: (1 + 3) / 2 = 2
    np.testing.assert_allclose(field, [2.0])
    # along y: g(1) = 1.5 * (1 - exp(-1)), g(2) = 1.5 * (1 - exp(-2))
    g1 = 1.5 * (1 - np.exp(-1.0))
    g2 = 1.5 * (1 - np.exp(-2.0))
    # variance = 2 * g(1) - g(2) / 2
    np.testing.assert_allclose(variance, [2 * g1 - g2 / 2])


@pytest.mark.parametrize(
    "anis, angle",
    [(1.0, 0.0), (0.3, 0.0), (0.3, np.pi / 6), (2.5, -np.pi / 3)],
)
def test_2d_kriging_respects_model(anis, angle):
    model = Expo(
        dim=2, var=2.0, len_scale=3.0, anis=anis, angles=angle, rescale=1.0
    )
    assert_matches_model(model, PTS_2D, TARGETS_2D)


@pytest.mark.parametrize("anis", [[1.0, 1.0], [0.4, 0.7], [2.0, 0.5]])
def test_3d_kriging_respects_anisotropy(anis):
    model = Expo(dim=3, var=2.0, len_scale=3.0, anis=anis, rescale=1.0)
    assert_matches_model(model, PTS_3D, TARGETS_3D)


@pytest.mark.parametrize(
    "angles",
    [[0.6, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.6]],
    ids=["yaw", "pitch", "roll"],
)
def test_3d_kriging_respects_single_rotation(angles):
    model = Expo(
        dim=3,
        var=2.0,
        len_scale=3.0,
        anis=[0.4, 0.7],
        angles=angles,
        rescale=1.0,
    )
    assert_matches_model(model, PTS_3D, TARGETS_3D)


def test_3d_kriging_respects_combined_rotation():
    model = Expo(
        dim=3,
        var=2.0,
        len_scale=3.0,
        anis=[0.4, 0.7],
        angles=[0.6, -0.4, 0.9],
        rescale=1.0,
    )
    assert_matches_model(model, PTS_3D, TARGETS_3D)


def test_kwargs_follow_changed_model_parameters():
    model = Expo(dim=2, var=1.0, len_scale=1.0, rescale=1.0)
    model.pykrige_kwargs  # access once before changing the model
    model.var = 3.0
    model.len_scale = 4.0
    assert_matches_model(model, PTS_2D, TARGETS_2D)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget.", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.
# NOT SETTLED: `pykrige_kwargs` names no keys, target routines or supported dimensions; which pykrige arguments should it return for 1D, 2D, 3D, higher-dimensional and latlon models?
