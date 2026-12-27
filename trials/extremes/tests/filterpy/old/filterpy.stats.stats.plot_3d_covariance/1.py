import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D

from filterpy.stats.stats import plot_3d_covariance


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def calls(monkeypatch):
    """Record every plot_surface call while still drawing the surface."""
    recorded = []
    original = Axes3D.plot_surface

    def spy(self, X, Y, Z, *args, **kwargs):
        points = np.stack(
            [np.asarray(a, dtype=float).ravel() for a in (X, Y, Z)], axis=1
        )
        recorded.append({"ax": self, "points": points, "kwargs": kwargs})
        return original(self, X, Y, Z, *args, **kwargs)

    monkeypatch.setattr(Axes3D, "plot_surface", spy)
    return recorded


def make_ax():
    fig = plt.figure()
    return fig, fig.add_subplot(111, projection="3d")


def mahalanobis_sq(points, mean, cov):
    d = points - np.asarray(mean, dtype=float)
    return np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d)


def test_draws_one_surface_on_given_axis(calls):
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax)
    assert len(calls) == 1
    assert calls[0]["ax"] is ax


def test_unit_covariance_gives_unit_sphere(calls):
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax)
    # x^2 + y^2 + z^2 = std^2 = 1^2 = 1
    radius_sq = np.sum(calls[0]["points"] ** 2, axis=1)
    np.testing.assert_allclose(radius_sq, 1.0, rtol=1e-7)


@pytest.mark.parametrize("std", [1.0, 2.0, 3.0])
def test_diagonal_covariance_semi_axes(calls, std):
    _, ax = make_ax()
    mean = np.array([10.0, -20.0, 30.0])
    plot_3d_covariance(mean, np.diag([4.0, 9.0, 16.0]), std=std, ax=ax)
    points = calls[0]["points"]
    # semi-axes = std * sqrt([4, 9, 16]) = std * [2, 3, 4]
    expected = std * np.array([2.0, 3.0, 4.0])
    # 1% allows for the finite sampling of the surface
    np.testing.assert_allclose(points.max(axis=0) - mean, expected, rtol=0.01)
    np.testing.assert_allclose(mean - points.min(axis=0), expected, rtol=0.01)


def test_correlated_covariance_points_lie_on_std_surface(calls):
    _, ax = make_ax()
    mean = [1.0, 2.0, 3.0]
    cov = np.array([[4.0, 1.5, 0.5], [1.5, 3.0, 1.0], [0.5, 1.0, 2.0]])
    plot_3d_covariance(mean, cov, std=2.0, ax=ax)
    # (p - mean)' cov^-1 (p - mean) = std^2 = 2^2 = 4
    np.testing.assert_allclose(
        mahalanobis_sq(calls[0]["points"], mean, cov), 4.0, rtol=1e-7
    )


def test_correlated_covariance_orientation_and_extent(calls):
    _, ax = make_ax()
    cov = np.array([[5.0, 4.0, 0.0], [4.0, 5.0, 0.0], [0.0, 0.0, 1.0]])
    plot_3d_covariance([0, 0, 0], cov, ax=ax, N=200)
    points = calls[0]["points"]
    # eigenvalue 5 + 4 = 9 along (1, 1, 0)/sqrt(2): semi-axis sqrt(9) = 3
    major = points @ (np.array([1.0, 1.0, 0.0]) / np.sqrt(2))
    # eigenvalue 5 - 4 = 1 along (1, -1, 0)/sqrt(2): semi-axis sqrt(1) = 1
    minor = points @ (np.array([1.0, -1.0, 0.0]) / np.sqrt(2))
    assert major.max() == pytest.approx(3.0, rel=0.01)
    assert minor.max() == pytest.approx(1.0, rel=0.01)


@pytest.mark.parametrize(
    "mean",
    [[1, 2, 3], (1, 2, 3), np.array([1, 2, 3]), np.array([[1, 2, 3]])],
)
def test_mean_accepts_row_vector_convertible_types(calls, mean):
    _, ax = make_ax()
    plot_3d_covariance(mean, np.eye(3), ax=ax)
    # distance^2 from (1, 2, 3) = std^2 = 1
    np.testing.assert_allclose(
        mahalanobis_sq(calls[0]["points"], [1, 2, 3], np.eye(3)), 1.0, rtol=1e-7
    )


def test_new_3d_axis_created_on_current_figure(calls):
    fig = plt.figure()
    plot_3d_covariance([0, 0, 0], np.eye(3))
    assert len(calls) == 1
    assert calls[0]["ax"].name == "3d"
    assert calls[0]["ax"] in fig.axes


def test_title_is_set():
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, title="My ellipsoid")
    assert ax.get_title() == "My ellipsoid"


def test_axis_labels_by_default():
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("X", "Y", "Z")


def test_axis_labels_disabled():
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, label_xyz=False)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("", "", "")


def test_color_and_alpha_applied():
    fig, ax = make_ax()
    plot_3d_covariance(
        [0, 0, 0], np.eye(3), ax=ax, color="red", alpha=0.5, shade=False
    )
    fig.canvas.draw()
    faces = np.atleast_2d(ax.collections[-1].get_facecolor())
    # red = (1, 0, 0), alpha = 0.5
    np.testing.assert_allclose(
        faces, np.tile(to_rgba("red", 0.5), (len(faces), 1))
    )


@pytest.mark.parametrize("shade", [True, False])
def test_shade_controls_face_shading(shade):
    fig, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, color="red", shade=shade)
    fig.canvas.draw()
    faces = np.atleast_2d(ax.collections[-1].get_facecolor())
    # shading varies face colour with orientation; without it all faces match
    varies = bool(np.ptp(faces[:, :3], axis=0).max() > 1e-6)
    assert varies is shade


def test_extra_kwargs_reach_plot_surface(calls):
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, linewidth=2.5)
    assert calls[0]["kwargs"]["linewidth"] == 2.5


def test_larger_N_computes_more_points(calls):
    _, ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, N=10)
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, N=40)
    assert len(calls[1]["points"]) > len(calls[0]["points"])


def test_limit_xyz_fits_ellipsoid_in_axis_range(calls):
    _, ax = make_ax()
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    plot_3d_covariance([10, -20, 30], np.diag([4.0, 9.0, 16.0]), ax=ax)
    points = calls[0]["points"]
    limits = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
    for i, (low, high) in enumerate(limits):
        assert low <= points[:, i].min() + 1e-9
        assert high >= points[:, i].max() - 1e-9


def test_limit_xyz_false_keeps_existing_limits():
    _, ax = make_ax()
    ax.set_xlim(-100, 100)
    ax.set_ylim(-200, 200)
    ax.set_zlim(-300, 300)
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, limit_xyz=False)
    assert ax.get_xlim() == pytest.approx((-100, 100))
    assert ax.get_ylim() == pytest.approx((-200, 200))
    assert ax.get_zlim() == pytest.approx((-300, 300))


# LOOKS WRONG: `ax` is typed as matplotlib.axes._subplots.Axes3DSubplot, I would expect mpl_toolkits.mplot3d.axes3d.Axes3D, because current Matplotlib no longer provides the former class.

# NOT SETTLED: no return value is documented. Should the function return nothing, or the axis or surface it drew?
# NOT SETTLED: "fit the ellipse" may mean tight limits on each axis or equal ranges on all three. Which is intended, and with how much margin?
