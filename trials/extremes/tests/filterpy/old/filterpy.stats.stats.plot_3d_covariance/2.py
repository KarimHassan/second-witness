import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from filterpy.stats.stats import plot_3d_covariance


@pytest.fixture(autouse=True)
def close_figures():
    plt.close("all")
    yield
    plt.close("all")


def make_ax():
    fig = plt.figure()
    return fig.add_subplot(111, projection="3d")


def capture_surface(mean, cov, **kwargs):
    """Call the function and record the X, Y, Z grids given to plot_surface."""
    ax = make_ax()
    original = ax.plot_surface
    calls = []

    def spy(X, Y, Z, *args, **kw):
        calls.append(tuple(np.asarray(a, dtype=float) for a in (X, Y, Z)))
        return original(X, Y, Z, *args, **kw)

    ax.plot_surface = spy
    plot_3d_covariance(mean, cov, ax=ax, **kwargs)
    assert len(calls) == 1
    points = np.stack([a.ravel() for a in calls[0]], axis=1)
    return ax, points


def surface_collection(ax):
    ax.figure.canvas.draw()
    assert len(ax.collections) == 1
    return ax.collections[0]


def mahalanobis(points, mean, cov):
    d = points - np.asarray(mean, dtype=float)
    return np.sqrt(np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d))


def test_diagonal_cov_extents_are_std_times_sigma():
    mean = [1.0, 2.0, 3.0]
    cov = np.diag([4.0, 9.0, 16.0])
    _, p = capture_surface(mean, cov, std=1.0)
    # min = mean - 1*sqrt(var): 1-2=-1, 2-3=-1, 3-4=-1
    np.testing.assert_allclose(p.min(axis=0), [-1.0, -1.0, -1.0], atol=0.03)
    # max = mean + 1*sqrt(var): 1+2=3, 2+3=5, 3+4=7
    np.testing.assert_allclose(p.max(axis=0), [3.0, 5.0, 7.0], atol=0.03)


def test_std_scales_semi_axes():
    cov = np.diag([4.0, 9.0, 16.0])
    _, p = capture_surface([0.0, 0.0, 0.0], cov, std=2.0)
    # 2*sqrt(4)=4, 2*sqrt(9)=6, 2*sqrt(16)=8
    np.testing.assert_allclose(p.max(axis=0), [4.0, 6.0, 8.0], rtol=0.01)
    np.testing.assert_allclose(p.min(axis=0), [-4.0, -6.0, -8.0], rtol=0.01)


@pytest.mark.parametrize("std", [0.5, 1.0, 3.0])
def test_correlated_cov_points_lie_on_std_ellipsoid(std):
    mean = [-2.0, 5.0, 0.5]
    cov = np.array([[4.0, 1.5, 0.5],
                    [1.5, 3.0, -1.0],
                    [0.5, -1.0, 2.0]])
    _, p = capture_surface(mean, cov, std=std)
    # every surface point: sqrt((p-mean)' cov^-1 (p-mean)) = std
    np.testing.assert_allclose(mahalanobis(p, mean, cov), std, rtol=1e-7)


def test_correlated_cov_extents():
    cov = np.array([[4.0, 1.5, 0.5],
                    [1.5, 3.0, -1.0],
                    [0.5, -1.0, 2.0]])
    _, p = capture_surface([0.0, 0.0, 0.0], cov, std=1.0)
    # extent of x'cov^-1 x = 1 along axis i is sqrt(cov[i,i]):
    # sqrt(4)=2, sqrt(3)=1.7320508, sqrt(2)=1.4142136
    expected = np.array([2.0, 1.7320508, 1.4142136])
    np.testing.assert_allclose(p.max(axis=0), expected, rtol=0.01)
    np.testing.assert_allclose(p.min(axis=0), -expected, rtol=0.01)


@pytest.mark.parametrize("mean", [
    (1.0, 2.0, 3.0),
    np.array([1.0, 2.0, 3.0]),
    np.array([[1.0, 2.0, 3.0]]),
    np.array([[1.0], [2.0], [3.0]]),
])
def test_mean_accepts_row_vector_convertible_types(mean):
    _, p = capture_surface(mean, np.eye(3))
    # unit sphere about (1,2,3): distance from centre = 1
    np.testing.assert_allclose(
        np.linalg.norm(p - np.array([1.0, 2.0, 3.0]), axis=1), 1.0, rtol=1e-7)


def test_larger_N_gives_more_points():
    _, coarse = capture_surface([0, 0, 0], np.eye(3), N=10)
    _, fine = capture_surface([0, 0, 0], np.eye(3), N=30)
    # 30 segments > 10 segments
    assert len(fine) > len(coarse)


def test_new_3d_axis_created_on_current_figure():
    fig = plt.figure()
    plot_3d_covariance([0, 0, 0], np.eye(3))
    assert plt.gcf() is fig
    assert any(a.name == "3d" for a in fig.axes)


def test_title_is_set():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, title="My covariance")
    assert ax.get_title() == "My covariance"


def test_labels_set_by_default():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("X", "Y", "Z")


def test_labels_omitted_when_disabled():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, label_xyz=False)
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()) == ("", "", "")


def test_color_and_alpha_applied_without_shading():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, color="red",
                       alpha=0.25, shade=False)
    colors = np.atleast_2d(surface_collection(ax).get_facecolor())
    # red = (1,0,0), alpha = 0.25
    expected = np.tile(to_rgba("red", 0.25), (len(colors), 1))
    np.testing.assert_allclose(colors, expected)


def test_shading_varies_face_colors():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, color="red", shade=True)
    colors = np.atleast_2d(surface_collection(ax).get_facecolor())
    # shaded sphere: faces at different angles have different colours
    assert len(np.unique(colors.round(3), axis=0)) > 1


def test_kwargs_forwarded_to_plot_surface():
    ax = make_ax()
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, label="my-ellipsoid")
    assert surface_collection(ax).get_label() == "my-ellipsoid"


def test_limits_contain_ellipsoid():
    ax = make_ax()
    plot_3d_covariance([10.0, -20.0, 30.0], np.diag([4.0, 9.0, 16.0]),
                       ax=ax, std=2.0)
    # x: 10 -/+ 2*2 = (6, 14); y: -20 -/+ 2*3 = (-26, -14);
    # z: 30 -/+ 2*4 = (22, 38); 0.05 allows for discretisation
    for limits, lo, hi in [(ax.get_xlim(), 6.0, 14.0),
                           (ax.get_ylim(), -26.0, -14.0),
                           (ax.get_zlim(), 22.0, 38.0)]:
        assert min(limits) <= lo + 0.05
        assert max(limits) >= hi - 0.05


def test_limit_xyz_false_keeps_existing_limits():
    ax = make_ax()
    ax.set_xlim(-100, 100)
    ax.set_ylim(-200, 200)
    ax.set_zlim(-300, 300)
    plot_3d_covariance([0, 0, 0], np.eye(3), ax=ax, limit_xyz=False)
    # limits were set by the caller and must not be changed
    np.testing.assert_allclose(ax.get_xlim(), (-100, 100))
    np.testing.assert_allclose(ax.get_ylim(), (-200, 200))
    np.testing.assert_allclose(ax.get_zlim(), (-300, 300))


# NOT SETTLED: the documentation gives no return value; should the function return nothing, or the axis or surface it drew?
