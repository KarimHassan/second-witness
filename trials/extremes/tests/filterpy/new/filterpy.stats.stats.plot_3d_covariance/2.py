import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D

from filterpy.stats.stats import plot_3d_covariance

MEAN = np.array([1.0, -2.0, 3.0])
DIAG = np.diag([4.0, 9.0, 16.0])
FULL = np.array([[4.0, 1.2, 0.6],
                 [1.2, 3.0, 0.5],
                 [0.6, 0.5, 2.0]])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def surfaces(monkeypatch):
    """Record every surface passed to Axes3D.plot_surface."""
    calls = []
    original = Axes3D.plot_surface

    def spy(self, X, Y, Z, *args, **kwargs):
        points = np.stack([np.array(X, float), np.array(Y, float),
                           np.array(Z, float)], axis=-1)
        calls.append({"points": points, "kwargs": kwargs, "ax": self})
        return original(self, X, Y, Z, *args, **kwargs)

    monkeypatch.setattr(Axes3D, "plot_surface", spy)
    return calls


def new_ax():
    return plt.figure().add_subplot(111, projection="3d")


def assert_on_ellipsoid(points, mean, cov, std, scale=1.0):
    # (p - mean)' cov^-1 (p - mean) = std^2, evaluated in units of `scale`
    d = (points.reshape(-1, 3) - mean) / scale
    unit_cov = cov / scale / scale
    q = np.einsum("ij,jk,ik->i", d, np.linalg.inv(unit_cov), d)
    np.testing.assert_allclose(q, std**2, rtol=1e-6)


def half_widths(points, mean):
    p = points.reshape(-1, 3)
    return (p.max(axis=0) - mean), (mean - p.min(axis=0))


def assert_limits_contain(ax, points):
    p = points.reshape(-1, 3)
    for i, (lo, hi) in enumerate([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]):
        slack = 1e-9 * (p[:, i].max() - p[:, i].min())
        assert lo <= p[:, i].min() + slack
        assert hi >= p[:, i].max() - slack


def test_diagonal_covariance_points_lie_on_one_sigma_ellipsoid(surfaces):
    plot_3d_covariance(MEAN, DIAG, ax=new_ax())
    assert len(surfaces) >= 1
    # q = std^2 = 1^2 = 1
    assert_on_ellipsoid(surfaces[-1]["points"], MEAN, DIAG, 1.0)


def test_diagonal_covariance_half_widths(surfaces):
    plot_3d_covariance(MEAN, DIAG, ax=new_ax())
    upper, lower = half_widths(surfaces[-1]["points"], MEAN)
    # std*sqrt(var) = 1*[sqrt(4), sqrt(9), sqrt(16)] = [2, 3, 4]
    np.testing.assert_allclose(upper, [2.0, 3.0, 4.0], rtol=1e-2)
    np.testing.assert_allclose(lower, [2.0, 3.0, 4.0], rtol=1e-2)


@pytest.mark.parametrize("std", [0.5, 1.0, 3.0])
def test_correlated_covariance_uses_std_multiple(surfaces, std):
    plot_3d_covariance(MEAN, FULL, std=std, ax=new_ax())
    points = surfaces[-1]["points"]
    # q = std^2: 0.25, 1, 9
    assert_on_ellipsoid(points, MEAN, FULL, std)
    upper, lower = half_widths(points, MEAN)
    # half width along axis i = std*sqrt(cov_ii) = std*[2, sqrt(3), sqrt(2)]
    expected = std * np.sqrt([4.0, 3.0, 2.0])
    np.testing.assert_allclose(upper, expected, rtol=1e-2)
    np.testing.assert_allclose(lower, expected, rtol=1e-2)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(surfaces, scale):
    mean = MEAN * scale
    # covariance has squared units: cov * scale^2 = 1e-24 or 1e24 times FULL
    cov = FULL * scale**2
    ax = new_ax()
    plot_3d_covariance(mean, cov, std=2.0, ax=ax)
    points = surfaces[-1]["points"]
    # q = 2^2 = 4
    assert_on_ellipsoid(points, mean, cov, 2.0, scale=scale)
    upper, lower = half_widths(points, mean)
    # 2*[sqrt(4), sqrt(3), sqrt(2)]*scale
    expected = 2.0 * np.sqrt([4.0, 3.0, 2.0]) * scale
    np.testing.assert_allclose(upper, expected, rtol=1e-2)
    np.testing.assert_allclose(lower, expected, rtol=1e-2)
    assert_limits_contain(ax, points)
    # largest diameter = 2*2*sqrt(4)*scale = 8*scale; a fitted range is
    # well within ten times that
    for lo, hi in [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]:
        assert hi - lo <= 80.0 * scale


@pytest.mark.parametrize("mean", [
    [1.0, -2.0, 3.0],
    (1.0, -2.0, 3.0),
    np.array([[1.0, -2.0, 3.0]]),
    np.array([[1.0], [-2.0], [3.0]]),
])
def test_mean_accepts_row_vector_convertible_types(surfaces, mean):
    plot_3d_covariance(mean, DIAG, ax=new_ax())
    assert_on_ellipsoid(surfaces[-1]["points"], MEAN, DIAG, 1.0)


def test_second_call_with_changed_std(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, FULL, std=1.0, ax=ax)
    plot_3d_covariance(MEAN, FULL, std=3.0, ax=ax)
    # second surface: q = 3^2 = 9
    assert_on_ellipsoid(surfaces[-1]["points"], MEAN, FULL, 3.0)


def test_second_call_after_modifying_inputs_in_place(surfaces):
    mean = MEAN.copy()
    cov = DIAG.copy()
    ax = new_ax()
    plot_3d_covariance(mean, cov, ax=ax)
    mean[0] = 10.0
    cov[0, 0] = 25.0
    plot_3d_covariance(mean, cov, ax=ax)
    # new mean = [10, -2, 3], new variances = [25, 9, 16], q = 1
    assert_on_ellipsoid(surfaces[-1]["points"], np.array([10.0, -2.0, 3.0]),
                        np.diag([25.0, 9.0, 16.0]), 1.0)


def test_inputs_are_not_modified():
    mean = MEAN.copy()
    cov = FULL.copy()
    plot_3d_covariance(mean, cov, std=2.0, ax=new_ax())
    np.testing.assert_array_equal(mean, MEAN)
    np.testing.assert_array_equal(cov, FULL)


def test_limit_xyz_fits_offset_ellipsoid(surfaces):
    mean = np.array([100.0, -50.0, 20.0])
    ax = new_ax()
    plot_3d_covariance(mean, DIAG, std=2.0, ax=ax)
    assert_limits_contain(ax, surfaces[-1]["points"])


def test_limit_xyz_false_leaves_limits_to_matplotlib(surfaces):
    mean = np.array([100.0, -50.0, 20.0])
    ax = new_ax()
    plot_3d_covariance(mean, DIAG, ax=ax, limit_xyz=False)

    reference = new_ax()
    points = surfaces[-1]["points"]
    reference.plot_surface(points[..., 0], points[..., 1], points[..., 2])

    np.testing.assert_allclose(ax.get_xlim(), reference.get_xlim(), rtol=1e-6)
    np.testing.assert_allclose(ax.get_ylim(), reference.get_ylim(), rtol=1e-6)
    np.testing.assert_allclose(ax.get_zlim(), reference.get_zlim(), rtol=1e-6)


def test_generates_3d_axis_on_current_figure(surfaces):
    fig = plt.figure()
    plot_3d_covariance(MEAN, DIAG)
    assert plt.gcf() is fig
    assert surfaces[-1]["ax"] in fig.axes
    assert surfaces[-1]["ax"].name == "3d"


def test_title_is_set():
    ax = new_ax()
    plot_3d_covariance(MEAN, DIAG, ax=ax, title="covariance")
    assert ax.get_title() == "covariance"


def test_labels_are_set_by_default():
    ax = new_ax()
    plot_3d_covariance(MEAN, DIAG, ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("X", "Y", "Z")


def test_labels_can_be_disabled():
    ax = new_ax()
    plot_3d_covariance(MEAN, DIAG, ax=ax, label_xyz=False)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("", "", "")


def test_color_and_alpha_without_shading():
    ax = new_ax()
    plot_3d_covariance(MEAN, DIAG, ax=ax, color="red", alpha=0.3, shade=False)
    faces = np.atleast_2d(ax.collections[-1].get_facecolor())
    # red = (1, 0, 0), alpha = 0.3
    expected = np.tile(to_rgba("red", 0.3), (len(faces), 1))
    np.testing.assert_allclose(faces, expected, rtol=1e-6)


def test_shade_varies_face_colors():
    ax = new_ax()
    plot_3d_covariance(MEAN, DIAG, ax=ax, color="red", shade=True)
    faces = np.atleast_2d(ax.collections[-1].get_facecolor())
    assert len(np.unique(faces.round(6), axis=0)) > 1


@pytest.mark.parametrize("n", [10, 25])
def test_n_controls_grid_resolution(surfaces, n):
    plot_3d_covariance(MEAN, DIAG, ax=new_ax(), N=n)
    shape = surfaces[-1]["points"].shape
    # n segments may be counted as n samples or n + 1 samples
    assert shape[0] in (n, n + 1)
    assert shape[1] in (n, n + 1)


def test_extra_kwargs_reach_plot_surface(surfaces):
    plot_3d_covariance(MEAN, DIAG, ax=new_ax(), linewidth=2.5)
    assert surfaces[-1]["kwargs"]["linewidth"] == 2.5

# NOT SETTLED: limit_xyz "fit the ellipse" does not define the ranges; should each axis be fitted separately or should all three share one scale, and with how much padding?
