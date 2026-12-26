import numpy as np
import pytest

from gstools.covmodel.base import CovModel


class ExpModel(CovModel):
    def cor(self, h):
        return np.exp(-np.abs(h))


def make(dim, angles=0.0, **kwargs):
    anis = 0.5 if dim == 2 else [0.5, 0.25]
    kwargs.setdefault("anis", anis)
    return ExpModel(dim=dim, var=2.0, len_scale=3.0, angles=angles, **kwargs)


def matches_anisotropy(model, axes):
    r = np.array([0.5, 1.0, 4.0])
    return all(
        np.allclose(
            model.vario_spatial(np.outer(axes[i], r)),
            model.vario_axis(r, axis=i),
        )
        for i in range(model.dim)
    )


def axes_as_rows(model):
    """Return the axes one per row, whichever layout the method uses."""
    result = np.asarray(model.main_axes(), dtype=float)
    for axes in (result, result.T):
        if matches_anisotropy(model, axes):
            return axes
    pytest.fail("main_axes does not give the axes of anisotropy")


@pytest.mark.parametrize("dim", [2, 3])
def test_no_rotation_gives_cartesian_axes(dim):
    # zero angles: the rotated system is the original one, so identity
    np.testing.assert_allclose(make(dim).main_axes(), np.eye(dim), atol=1e-12)


def test_one_dimension_single_axis():
    # a 1D system has the single axis (1)
    model = ExpModel(dim=1)
    np.testing.assert_allclose(model.main_axes(), [[1.0]], atol=1e-12)


@pytest.mark.parametrize(
    "dim, angles",
    [
        (2, 0.3),
        (2, 2.5),
        (3, [0.3, 0.0, 0.0]),
        (3, [0.0, 0.4, 0.0]),
        (3, [0.0, 0.0, 0.5]),
        (3, [0.3, 0.4, 0.5]),
        (3, [-1.2, 0.7, 2.1]),
    ],
)
def test_axes_are_right_handed_orthonormal(dim, angles):
    axes = np.asarray(make(dim, angles).main_axes())
    assert axes.shape == (dim, dim)
    # orthonormal: A A^T = I
    np.testing.assert_allclose(axes @ axes.T, np.eye(dim), atol=1e-12)
    # a rotation keeps handedness: det = +1
    assert np.linalg.det(axes) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "dim, angles",
    [
        (2, 0.3),
        (2, 2.5),
        (3, [0.3, 0.0, 0.0]),
        (3, [0.0, 0.4, 0.0]),
        (3, [0.0, 0.0, 0.5]),
        (3, [0.3, 0.4, 0.5]),
        (3, [-1.2, 0.7, 2.1]),
    ],
)
def test_axes_are_axes_of_anisotropy(dim, angles):
    # along axis i the spatial variogram must equal the variogram of axis i
    model = make(dim, angles)
    axes = axes_as_rows(model)
    assert matches_anisotropy(model, axes)


def test_2d_rotation_magnitudes():
    axes = np.asarray(make(2, np.pi / 6).main_axes())
    # |cos 30deg| = sqrt(3)/2 on the diagonal, |sin 30deg| = 1/2 off it
    c, s = np.sqrt(3) / 2, 0.5
    np.testing.assert_allclose(np.abs(axes), [[c, s], [s, c]], atol=1e-12)


def test_2d_quarter_turn_swaps_axes():
    axes = np.asarray(make(2, np.pi / 2).main_axes())
    # cos 90deg = 0, |sin 90deg| = 1
    np.testing.assert_allclose(np.abs(axes), [[0, 1], [1, 0]], atol=1e-12)


@pytest.mark.parametrize(
    "angles, expected_abs",
    [
        # yaw 0.3 about z: z fixed, x and y mix with |cos 0.3|, |sin 0.3|
        (
            [0.3, 0.0, 0.0],
            [
                [np.cos(0.3), np.sin(0.3), 0],
                [np.sin(0.3), np.cos(0.3), 0],
                [0, 0, 1],
            ],
        ),
        # pitch 0.4 about y: y fixed, x and z mix
        (
            [0.0, 0.4, 0.0],
            [
                [np.cos(0.4), 0, np.sin(0.4)],
                [0, 1, 0],
                [np.sin(0.4), 0, np.cos(0.4)],
            ],
        ),
        # roll 0.5 about x: x fixed, y and z mix
        (
            [0.0, 0.0, 0.5],
            [
                [1, 0, 0],
                [0, np.cos(0.5), np.sin(0.5)],
                [0, np.sin(0.5), np.cos(0.5)],
            ],
        ),
    ],
)
def test_3d_single_angle_magnitudes(angles, expected_abs):
    axes = np.asarray(make(3, angles).main_axes())
    np.testing.assert_allclose(np.abs(axes), expected_abs, atol=1e-12)


def test_3d_main_axis_from_yaw_and_pitch():
    axes = axes_as_rows(make(3, [0.3, 0.4, 0.5]))
    # roll turns about the main axis, so only yaw and pitch set its direction:
    # (|cos 0.3 cos 0.4|, |sin 0.3 cos 0.4|, |sin 0.4|)
    expected = [
        np.cos(0.3) * np.cos(0.4),
        np.sin(0.3) * np.cos(0.4),
        np.sin(0.4),
    ]
    np.testing.assert_allclose(np.abs(axes[0]), expected, atol=1e-12)


@pytest.mark.parametrize("dim, angles", [(2, 0.7), (3, [0.3, 0.4, 0.5])])
def test_axes_independent_of_scales(dim, angles):
    # axes are directions: variance, length scale and anisotropy do not enter
    first = make(dim, angles)
    second = ExpModel(
        dim=dim, var=7.0, len_scale=11.0, anis=0.1, nugget=1.0, angles=angles
    )
    np.testing.assert_allclose(
        first.main_axes(), second.main_axes(), atol=1e-12
    )


def test_temporal_axis_unaffected_by_spatial_rotation():
    model = ExpModel(spatial_dim=2, temporal=True, angles=0.6)
    axes = np.asarray(model.main_axes())
    # 2 spatial + 1 time = 3 axes; rotation about z leaves the time axis (0,0,1)
    assert axes.shape == (3, 3)
    np.testing.assert_allclose(axes[2], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(axes[:, 2], [0, 0, 1], atol=1e-12)


# LOOKS WRONG: `anis_bounds` is documented as "Bounds for the nugget", I would expect "Bounds for the anisotropy ratios", because `nugget_bounds` already covers the nugget.
# NOT SETTLED: `main_axes` does not say whether the axes are the rows or the columns of the result, so which should a caller index?
# NOT SETTLED: the positive sense of the angles (and of pitch in particular) is not stated, so which way does a positive angle turn each axis?
