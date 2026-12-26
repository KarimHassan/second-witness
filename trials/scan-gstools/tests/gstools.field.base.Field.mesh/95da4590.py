import meshio
import numpy as np
import pytest

from gstools.field.base import Field

# 2D points: p0..p5
POINTS_2D = np.array(
    [[0, 0], [3, 0], [0, 3], [3, 3], [6, 0], [6, 3]], dtype=float
)


def trend_1d(x):
    return 2 * x


def trend_2d(x, y):
    return x + 10 * y


def trend_3d(x, y, z):
    return x + 10 * y + 100 * z


def mixed_mesh():
    cells = [
        ("triangle", np.array([[0, 1, 2], [1, 3, 2]])),
        ("quad", np.array([[1, 4, 5, 3]])),
    ]
    return meshio.Mesh(POINTS_2D.copy(), cells)


def mesh_3d():
    points = np.array([[1, 100, 2], [4, 200, 3], [7, 300, 5]], dtype=float)
    return meshio.Mesh(points, [("triangle", np.array([[0, 1, 2]]))])


class ScaledField(Field):
    """Field whose call accepts an extra keyword argument."""

    def __call__(self, *args, scale=1.0, **kwargs):
        return scale * super().__call__(*args, **kwargs)


class TwoFields(Field):
    """Field whose call produces two fields."""

    def __call__(self, *args, **kwargs):
        field = super().__call__(*args, **kwargs)
        return field, -field


def test_default_stores_centroid_values_as_cell_data():
    mesh = mixed_mesh()
    Field(dim=2, trend=trend_2d).mesh(mesh)
    blocks = mesh.cell_data["field"]
    assert len(blocks) == 2
    # (0,0),(3,0),(0,3) -> (1,1) -> 1 + 10 = 11
    # (3,0),(3,3),(0,3) -> (2,2) -> 2 + 20 = 22
    np.testing.assert_allclose(blocks[0], [11.0, 22.0])
    # (3,0),(6,0),(6,3),(3,3) -> (4.5,1.5) -> 4.5 + 15 = 19.5
    np.testing.assert_allclose(blocks[1], [19.5])
    assert "field" not in mesh.point_data


def test_points_stores_vertex_values_as_point_data():
    mesh = mixed_mesh()
    Field(dim=2, trend=trend_2d).mesh(mesh, points="points")
    # x + 10*y: 0, 3, 0+30, 3+30, 6, 6+30
    np.testing.assert_allclose(
        mesh.point_data["field"], [0.0, 3.0, 30.0, 33.0, 6.0, 36.0]
    )
    assert "field" not in mesh.cell_data


def test_all_directions_in_3d():
    mesh = mesh_3d()
    Field(dim=3, trend=trend_3d).mesh(mesh, points="points")
    # 1+1000+200=1201, 4+2000+300=2304, 7+3000+500=3507
    np.testing.assert_allclose(mesh.point_data["field"], [1201, 2304, 3507])


@pytest.mark.parametrize("direction", ["xz", [0, 2]])
def test_direction_selects_axes_for_points(direction):
    mesh = mesh_3d()
    Field(dim=2, trend=trend_2d).mesh(
        mesh, points="points", direction=direction
    )
    # x + 10*z: 1+20=21, 4+30=34, 7+50=57
    np.testing.assert_allclose(mesh.point_data["field"], [21, 34, 57])


@pytest.mark.parametrize("direction", ["xz", [0, 2]])
def test_direction_selects_axes_for_centroids(direction):
    mesh = mesh_3d()
    Field(dim=2, trend=trend_2d).mesh(mesh, direction=direction)
    # x = (1+4+7)/3 = 4, z = (2+3+5)/3 = 10/3 -> 4 + 100/3 = 112/3
    np.testing.assert_allclose(mesh.cell_data["field"][0], [112 / 3])


def test_one_dimensional_field_on_chosen_direction():
    mesh = mesh_3d()
    Field(dim=1, trend=trend_1d).mesh(mesh, points="points", direction="y")
    # 2*y: 200, 400, 600
    np.testing.assert_allclose(mesh.point_data["field"], [200, 400, 600])


@pytest.mark.parametrize("name", ["head", ["head"]])
def test_custom_name(name):
    mesh = mixed_mesh()
    Field(dim=2, trend=trend_2d).mesh(mesh, points="points", name=name)
    # x + 10*y at the six points
    np.testing.assert_allclose(
        mesh.point_data["head"], [0, 3, 30, 33, 6, 36]
    )
    assert "field" not in mesh.point_data


def test_kwargs_are_forwarded_to_call():
    mesh = mixed_mesh()
    ScaledField(dim=2, trend=trend_2d).mesh(mesh, points="points", scale=2.0)
    # 2 * (0, 3, 30, 33, 6, 36)
    np.testing.assert_allclose(
        mesh.point_data["field"], [0, 6, 60, 66, 12, 72]
    )


def test_enough_names_for_several_fields():
    mesh = mixed_mesh()
    TwoFields(dim=2, trend=trend_2d).mesh(
        mesh, points="points", name=["a", "b"]
    )
    # first field x + 10*y, second its negative
    np.testing.assert_allclose(mesh.point_data["a"], [0, 3, 30, 33, 6, 36])
    np.testing.assert_allclose(
        mesh.point_data["b"], [0, -3, -30, -33, -6, -36]
    )


def test_too_few_names_get_digits_appended():
    mesh = mixed_mesh()
    TwoFields(dim=2, trend=trend_2d).mesh(mesh, points="points", name="a")
    keys = list(mesh.point_data)
    assert len(keys) == 2
    assert all(key.startswith("a") for key in keys)
    assert all(key == "a" or key[1:].isdigit() for key in keys)
    assert any(key[1:].isdigit() for key in keys)
    # sum of |values|: each field has 0+3+30+33+6+36 = 108
    sums = sorted(np.sum(mesh.point_data[key]) for key in keys)
    np.testing.assert_allclose(sums, [-108, 108])


@pytest.mark.parametrize("points", ["centroids", "points"])
def test_pyvista_mesh(points):
    pv = pytest.importorskip("pyvista")
    vertices = np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]], dtype=float)
    mesh = pv.PolyData(vertices, np.array([3, 0, 1, 2]))
    Field(dim=3, trend=trend_3d).mesh(mesh, points=points)
    if points == "centroids":
        # centroid (1,1,0) -> 1 + 10 + 0 = 11
        np.testing.assert_allclose(mesh.cell_data["field"], [11])
    else:
        # (0,0,0)->0, (3,0,0)->3, (0,3,0)->30
        np.testing.assert_allclose(mesh.point_data["field"], [0, 3, 30])


# NOT SETTLED: The order of `direction` entries (e.g. "zx" or [2, 0]) could set the field's axis order or be ignored. Does the first entry always become the field's first coordinate?
# NOT SETTLED: "Digits will be appended" does not give the numbering. For one name "a" and two fields, should the keys be "a", "a1" or "a0", "a1" or something else?
