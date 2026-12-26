import numpy as np
import pytest

from gstools.mps.nonstationary import resolve_spec


def _pos(shape):
    """Flat coordinate arrays, one per dimension, with integer coordinates."""
    axes = [np.arange(n, dtype=float) for n in shape]
    return tuple(m.ravel() for m in np.meshgrid(*axes, indexing="ij"))


def _assert_stationary(arr, stationary, grid_shape, expected_vector):
    expected_vector = np.asarray(expected_vector, dtype=float)
    assert stationary
    assert arr.shape == grid_shape + (expected_vector.size,)
    # every node holds the same component vector
    np.testing.assert_allclose(
        arr, np.broadcast_to(expected_vector, arr.shape)
    )
    # zero-copy broadcast view: no memory stride along any grid axis
    assert all(
        stride == 0
        for stride, length in zip(arr.strides[:-1], grid_shape)
        if length > 1
    )
    assert not arr.flags.writeable


@pytest.mark.parametrize("angles", [False, True])
def test_none_gives_no_array(angles):
    shape = (3, 4)
    arr, _ = resolve_spec(
        None, shape, 2, _pos(shape), "scale", angles=angles
    )
    assert arr is None


def test_scalar_scale_fills_every_component():
    shape = (3, 4)
    arr, stationary = resolve_spec(
        2.5, shape, 2, _pos(shape), "scale", positive=True
    )
    # single value fills both components: [2.5, 2.5]
    _assert_stationary(arr, stationary, shape, [2.5, 2.5])


def test_scalar_scale_fills_every_component_3d():
    shape = (2, 3, 4)
    arr, stationary = resolve_spec(
        3.0, shape, 3, _pos(shape), "scale", positive=True
    )
    # single value fills all three components: [3, 3, 3]
    _assert_stationary(arr, stationary, shape, [3.0, 3.0, 3.0])


def test_scalar_rotation_2d():
    shape = (3, 4)
    arr, stationary = resolve_spec(
        0.7, shape, 1, _pos(shape), "rotation", angles=True
    )
    # 2D has one angle: [0.7]
    _assert_stationary(arr, stationary, shape, [0.7])


def test_scalar_rotation_3d_sets_only_first_angle():
    shape = (2, 3, 4)
    arr, stationary = resolve_spec(
        0.7, shape, 3, _pos(shape), "rotation", angles=True
    )
    # first angle 0.7, the other two zero: [0.7, 0, 0]
    _assert_stationary(arr, stationary, shape, [0.7, 0.0, 0.0])


def test_component_vector_scale_is_stationary():
    shape = (4, 5)
    arr, stationary = resolve_spec(
        [2.0, 0.5], shape, 2, _pos(shape), "scale", positive=True
    )
    # one value per component, repeated at each node: [2, 0.5]
    _assert_stationary(arr, stationary, shape, [2.0, 0.5])


def test_component_vector_rotation_3d_is_stationary():
    shape = (2, 3, 4)
    arr, stationary = resolve_spec(
        np.array([0.1, -0.2, 0.3]),
        shape,
        3,
        _pos(shape),
        "rotation",
        angles=True,
    )
    # all three angles given, so kept as given: [0.1, -0.2, 0.3]
    _assert_stationary(arr, stationary, shape, [0.1, -0.2, 0.3])


def test_scale_map_fills_every_component():
    shape = (2, 3)
    field = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    arr, stationary = resolve_spec(
        field, shape, 2, _pos(shape), "scale", positive=True
    )
    # node (i, j) holds [field[i, j], field[i, j]]
    expected = np.array(
        [
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            [[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]],
        ]
    )
    assert not stationary
    assert arr.shape == (2, 3, 2)  # (2, 3) + (2,)
    np.testing.assert_allclose(arr, expected)


def test_rotation_map_3d_sets_only_first_angle():
    shape = (2, 3, 4)
    field = np.arange(24, dtype=float).reshape(shape) / 10.0
    arr, stationary = resolve_spec(
        field, shape, 3, _pos(shape), "rotation", angles=True
    )
    assert not stationary
    assert arr.shape == (2, 3, 4, 3)  # (2, 3, 4) + (3,)
    # first angle is the map itself
    np.testing.assert_allclose(arr[..., 0], field)
    # second and third angles are 0
    np.testing.assert_allclose(arr[..., 1:], np.zeros((2, 3, 4, 2)))


def test_rotation_map_2d():
    shape = (2, 3)
    field = np.array([[0.0, 0.1, 0.2], [0.3, 0.4, 0.5]])
    arr, stationary = resolve_spec(
        field, shape, 1, _pos(shape), "rotation", angles=True
    )
    assert not stationary
    assert arr.shape == (2, 3, 1)  # (2, 3) + (1,)
    np.testing.assert_allclose(arr[..., 0], field)


def test_full_per_node_array_is_kept():
    shape = (2, 3)
    # 2 * 3 * 2 = 12 distinct positive values, 1..12
    field = np.arange(1, 13, dtype=float).reshape(2, 3, 2)
    arr, stationary = resolve_spec(
        field, shape, 2, _pos(shape), "scale", positive=True
    )
    assert not stationary
    assert arr.shape == (2, 3, 2)
    np.testing.assert_allclose(arr, field)


def test_callable_is_called_with_unpacked_coordinates():
    shape = (2, 3)
    pos = _pos(shape)
    calls = []

    def func(x, y):
        calls.append((np.array(x), np.array(y)))
        return 1.0 + x + 10.0 * y

    resolve_spec(func, shape, 2, pos, "scale", positive=True)
    assert calls
    np.testing.assert_allclose(calls[0][0], pos[0])
    np.testing.assert_allclose(calls[0][1], pos[1])


def test_callable_on_1d_grid_gives_value_at_each_node():
    shape = (4,)
    arr, stationary = resolve_spec(
        lambda x: 2.0 * x + 1.0,
        shape,
        1,
        _pos(shape),
        "scale",
        positive=True,
    )
    assert not stationary
    assert arr.shape == (4, 1)
    # x = 0, 1, 2, 3 gives 2x + 1 = 1, 3, 5, 7
    np.testing.assert_allclose(arr[:, 0], [1.0, 3.0, 5.0, 7.0])


def test_callable_scale_fills_every_component():
    shape = (2, 3)
    arr, stationary = resolve_spec(
        lambda x, y: 1.0 + x + 10.0 * y,
        shape,
        2,
        _pos(shape),
        "scale",
        positive=True,
    )
    assert not stationary
    assert arr.shape == (2, 3, 2)
    # both components are equal at each node
    np.testing.assert_allclose(arr[..., 0], arr[..., 1])
    # x in {0, 1}, y in {0, 1, 2}: 1 + x + 10y = 1, 2, 11, 12, 21, 22
    np.testing.assert_allclose(
        np.sort(arr[..., 0], axis=None), [1.0, 2.0, 11.0, 12.0, 21.0, 22.0]
    )


def test_callable_rotation_3d_sets_only_first_angle():
    shape = (2, 2, 2)
    arr, stationary = resolve_spec(
        lambda x, y, z: x + 2.0 * y + 4.0 * z,
        shape,
        3,
        _pos(shape),
        "rotation",
        angles=True,
    )
    assert not stationary
    assert arr.shape == (2, 2, 2, 3)
    # x, y, z in {0, 1}: x + 2y + 4z takes each of 0..7 once
    np.testing.assert_allclose(
        np.sort(arr[..., 0], axis=None), np.arange(8.0)
    )
    # second and third angles are 0
    np.testing.assert_allclose(arr[..., 1:], 0.0)


@pytest.mark.parametrize(
    "spec",
    [
        0.0,
        -1.0,
        [1.0, 0.0],
        [-2.0, 1.0],
        np.array([[1.0, 2.0, 3.0], [4.0, -5.0, 6.0]]),
        np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0]]),
        lambda x, y: x + y,  # equals 0 at the node (0, 0)
        lambda x, y: x + y - 10.0,  # at most 1 + 2 - 10 = -7
    ],
)
def test_positive_rejects_values_not_strictly_positive(spec):
    shape = (2, 3)
    with pytest.raises(Exception, match="scale"):
        resolve_spec(spec, shape, 2, _pos(shape), "scale", positive=True)


def test_non_positive_values_allowed_by_default():
    shape = (2, 3)
    arr, stationary = resolve_spec(
        -0.4, shape, 1, _pos(shape), "rotation", angles=True
    )
    # negative angle is kept: [-0.4]
    _assert_stationary(arr, stationary, shape, [-0.4])

# NOT SETTLED: the order in which a callable's flat per-node values map onto `grid_shape` is not stated; is it C order (last axis fastest) or Fortran order (first axis fastest)?
# NOT SETTLED: the layout for a callable returning several components per node is not stated; should it return `(n_nodes, n_comp)`, `(n_comp, n_nodes)` or a tuple of arrays?
