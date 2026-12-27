import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D

from filterpy.stats.stats import plot_3d_covariance


COV = np.array([[4.0, 1.2, 0.5],
                [1.2, 9.0, -2.0],
                [0.5, -2.0, 16.0]])
MEAN = np.array([1.0, -2.0, 3.0])


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def surfaces(monkeypatch):
    calls = []
    original = Axes3D.plot_surface

    def spy(self, X, Y, Z, *args, **kwargs):
        artist = original(self, X, Y, Z, *args, **kwargs)
        calls.append({
            "xyz": np.array([np.ravel(X), np.ravel(Y), np.ravel(Z)], dtype=float),
            "kwargs": kwargs,
            "artist": artist,
            "ax": self,
        })
        return artist

    monkeypatch.setattr(Axes3D, "plot_surface", spy)
    return calls


def new_ax():
    return plt.figure().add_subplot(111, projection="3d")


def assert_on_ellipsoid(xyz, mean, cov, std, scale=1.0):
    # Surface of the std-sigma ellipsoid: (p-mean)' cov^-1 (p-mean) = std**2.
    # Lengths are divided by `scale` and variances by scale**2 (unit invariant).
    d = (xyz - np.asarray(mean, dtype=float).reshape(3, 1)) / scale
    unit_cov = np.asarray(cov, dtype=float) / scale / scale
    m2 = np.sum(d * np.linalg.solve(unit_cov, d), axis=0)
    np.testing.assert_allclose(m2, std**2, rtol=1e-6)


def half_widths(xyz):
    return (xyz.max(axis=1) - xyz.min(axis=1)) / 2


def centers(xyz):
    return (xyz.max(axis=1) + xyz.min(axis=1)) / 2


@pytest.mark.parametrize("std", [0.5, 1.0, 3.0])
def test_points_lie_on_std_ellipsoid(surfaces, std):
    plot_3d_covariance(MEAN, COV, std=std, ax=new_ax())
    assert len(surfaces) == 1
    # squared Mahalanobis distance = std**2: 0.25, 1, 9
    assert_on_ellipsoid(surfaces[-1]["xyz"], MEAN, COV, std)


def test_default_std_is_one(surfaces):
    plot_3d_covariance(MEAN, COV, ax=new_ax())
    # default std = 1, so squared distance = 1**2 = 1
    assert_on_ellipsoid(surfaces[-1]["xyz"], MEAN, COV, 1.0)


def test_extent_and_center_of_correlated_ellipsoid(surfaces):
    plot_3d_covariance(MEAN, COV, std=2, ax=new_ax(), N=200)
    xyz = surfaces[-1]["xyz"]
    # half width along axis i = std*sqrt(cov[i,i]): 2*2=4, 2*3=6, 2*4=8
    np.testing.assert_allclose(half_widths(xyz), [4.0, 6.0, 8.0], rtol=1e-2)
    # center is the mean (1, -2, 3); grid sampling error is well below 0.1
    np.testing.assert_allclose(centers(xyz), [1.0, -2.0, 3.0], rtol=0, atol=0.1)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_units(surfaces, scale):
    mean = MEAN * scale
    cov = COV * scale**2
    plot_3d_covariance(mean, cov, std=2, ax=new_ax(), N=200)
    xyz = surfaces[-1]["xyz"]
    assert_on_ellipsoid(xyz, mean, cov, 2, scale=scale)
    # half widths = 2*(2, 3, 4)*scale = (4, 6, 8)*scale
    np.testing.assert_allclose(half_widths(xyz),
                               [4 * scale, 6 * scale, 8 * scale], rtol=1e-2)


@pytest.mark.parametrize("mean", [
    [1.0, -2.0, 3.0],
    (1.0, -2.0, 3.0),
    np.array([[1.0], [-2.0], [3.0]]),
    np.array([[1.0, -2.0, 3.0]]),
])
def test_mean_types(surfaces, mean):
    plot_3d_covariance(mean, COV, ax=new_ax())
    # every form is the row vector (1, -2, 3)
    assert_on_ellipsoid(surfaces[-1]["xyz"], [1, -2, 3], COV, 1.0)


def test_second_call_with_changed_std(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, COV, std=1, ax=ax)
    plot_3d_covariance(MEAN, COV, std=3, ax=ax)
    # second surface: squared distance = 3**2 = 9
    assert_on_ellipsoid(surfaces[-1]["xyz"], MEAN, COV, 3)


def test_second_call_with_cov_changed_in_place(surfaces):
    ax = new_ax()
    cov = np.diag([1.0, 4.0, 9.0])
    plot_3d_covariance(MEAN, cov, ax=ax, N=200)
    cov[0, 0] = 25.0
    plot_3d_covariance(MEAN, cov, ax=ax, N=200)
    # half widths = sqrt(25), sqrt(4), sqrt(9) = 5, 2, 3
    np.testing.assert_allclose(half_widths(surfaces[-1]["xyz"]),
                               [5.0, 2.0, 3.0], rtol=1e-2)


def test_inputs_are_not_modified(surfaces):
    mean, cov = MEAN.copy(), COV.copy()
    plot_3d_covariance(mean, cov, std=2, ax=new_ax())
    np.testing.assert_array_equal(mean, MEAN)
    np.testing.assert_array_equal(cov, COV)


def test_creates_3d_axis_on_current_figure(surfaces):
    fig = plt.figure()
    plot_3d_covariance(MEAN, COV)
    assert plt.gcf() is fig
    assert surfaces[-1]["ax"] in fig.axes
    assert surfaces[-1]["ax"].name == "3d"


def test_draws_on_given_axis(surfaces):
    ax = new_ax()
    other = new_ax()
    plot_3d_covariance(MEAN, COV, ax=ax)
    assert surfaces[-1]["ax"] is ax
    assert len(other.collections) == 0


def test_title(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, COV, ax=ax, title="my ellipsoid")
    assert ax.get_title() == "my ellipsoid"


def test_labels_by_default(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, COV, ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("X", "Y", "Z")


def test_labels_disabled(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, COV, ax=ax, label_xyz=False)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("", "", "")


def test_color_and_alpha(surfaces):
    ax = new_ax()
    plot_3d_covariance(MEAN, COV, ax=ax, color="red", alpha=0.3, shade=False)
    ax.figure.canvas.draw()
    faces = np.atleast_2d(surfaces[-1]["artist"].get_facecolor())
    # red with alpha 0.3 = (1, 0, 0, 0.3) on every face
    expected = np.tile(to_rgba("red", 0.3), (len(faces), 1))
    np.testing.assert_allclose(faces, expected)


@pytest.mark.parametrize("shade", [True, False])
def test_shade_setting_is_used(surfaces, shade):
    plot_3d_covariance(MEAN, COV, ax=new_ax(), shade=shade)
    assert surfaces[-1]["kwargs"].get("shade", True) == shade


def test_extra_kwargs_reach_plot_surface(surfaces):
    plot_3d_covariance(MEAN, COV, ax=new_ax(), linewidth=2.5)
    assert surfaces[-1]["kwargs"]["linewidth"] == 2.5


def test_larger_N_gives_more_points(surfaces):
    plot_3d_covariance(MEAN, COV, ax=new_ax(), N=10)
    plot_3d_covariance(MEAN, COV, ax=new_ax(), N=40)
    assert surfaces[1]["xyz"].shape[1] > surfaces[0]["xyz"].shape[1]


def test_limits_fit_ellipsoid(surfaces):
    ax = new_ax()
    mean = [10.0, -20.0, 30.0]
    plot_3d_covariance(mean, np.eye(3) * 4, std=2, ax=ax, N=200)
    xyz = surfaces[-1]["xyz"]
    for i, limits in enumerate([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]):
        lo, hi = sorted(limits)
        assert lo <= xyz[i].min() + 1e-9
        assert hi >= xyz[i].max() - 1e-9
        # ellipsoid width = 2*std*sqrt(4) = 8; a fitted range is below 2*8 = 16
        assert hi - lo < 16


# NOT SETTLED: no return value is documented. Should the function return nothing, or the surface or axis it drew on?
# NOT SETTLED: "fit the ellipse" does not define the limits. Should each axis be fitted separately, or should all share one range, and with how much margin?
