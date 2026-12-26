import numpy as np
import pytest

import gstools as gs
from gstools.field.tools import generate_on_mesh

meshio = pytest.importorskip("meshio")

SEED = 19970221

# vertices of a skewed 3D mesh made of two tetrahedra
TET_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 8.0, 0.0],
        [0.0, 0.0, 12.0],
        [4.0, 8.0, 12.0],
    ]
)
TET_CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
TET_CENTROIDS = np.array(
    [
        # ((0+4+0+0)/4, (0+0+8+0)/4, (0+0+0+12)/4)
        [1.0, 2.0, 3.0],
        # ((4+0+0+4)/4, (0+8+0+8)/4, (0+0+12+12)/4)
        [2.0, 4.0, 6.0],
    ]
)

# planar mesh in the xy-plane with one triangle block and one quad block
MIX_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.0, 6.0, 0.0],
        [7.0, 2.0, 0.0],
        [7.0, 8.0, 0.0],
    ]
)
TRIANGLES = np.array([[0, 1, 2]])
QUADS = np.array([[1, 3, 4, 2]])
# ((0+3+0)/3, (0+0+6)/3)
TRI_CENTROIDS = np.array([[1.0, 2.0]])
# ((3+7+7+0)/4, (0+2+8+6)/4)
QUAD_CENTROIDS = np.array([[4.25, 4.0]])


def make_srf(dim):
    model = gs.Gaussian(dim=dim, var=2.0, len_scale=3.0)
    return gs.SRF(model, mean=1.0)


def expected_field(coords, seed=SEED):
    """Evaluate a reference field at coordinates of shape (n, dim)."""
    srf = make_srf(coords.shape[1])
    return srf(tuple(coords.T), seed=seed, mesh_type="unstructured")


def tet_mesh():
    return meshio.Mesh(TET_POINTS.copy(), [("tetra", TET_CELLS.copy())])


def mixed_mesh():
    return meshio.Mesh(
        MIX_POINTS.copy(),
        [("triangle", TRIANGLES.copy()), ("quad", QUADS.copy())],
    )


def make_krige():
    model = gs.Gaussian(dim=2, var=2.0, len_scale=3.0)
    cond_pos = ([0.5, 5.0, 2.0], [0.5, 1.0, 7.0])
    cond_val = [1.0, 3.0, -2.0]
    return gs.krige.Ordinary(model, cond_pos=cond_pos, cond_val=cond_val)


def test_meshio_default_stores_centroid_values_as_cell_data():
    mesh = tet_mesh()
    generate_on_mesh(make_srf(3), mesh, seed=SEED)
    assert len(mesh.cell_data["field"]) == 1
    np.testing.assert_allclose(
        mesh.cell_data["field"][0], expected_field(TET_CENTROIDS)
    )
    assert "field" not in mesh.point_data


def test_meshio_points_stores_vertex_values_as_point_data():
    mesh = tet_mesh()
    generate_on_mesh(make_srf(3), mesh, points="points", seed=SEED)
    np.testing.assert_allclose(
        mesh.point_data["field"], expected_field(TET_POINTS)
    )
    assert "field" not in mesh.cell_data


def test_meshio_multiple_cell_blocks():
    mesh = mixed_mesh()
    generate_on_mesh(make_srf(2), mesh, direction="xy", seed=SEED)
    data = mesh.cell_data["field"]
    assert len(data) == 2
    np.testing.assert_allclose(data[0], expected_field(TRI_CENTROIDS))
    np.testing.assert_allclose(data[1], expected_field(QUAD_CENTROIDS))


@pytest.mark.parametrize(
    "direction, axes",
    [
        ("xy", [0, 1]),
        ("xz", [0, 2]),
        ("yz", [1, 2]),
        ([0, 2], [0, 2]),
        ([1, 2], [1, 2]),
    ],
)
def test_direction_selects_coordinates_for_centroids(direction, axes):
    mesh = tet_mesh()
    generate_on_mesh(make_srf(2), mesh, direction=direction, seed=SEED)
    # selected columns of the hand-computed centroids above
    np.testing.assert_allclose(
        mesh.cell_data["field"][0], expected_field(TET_CENTROIDS[:, axes])
    )


@pytest.mark.parametrize("direction, axis", [("x", 0), ("y", 1), ("z", 2)])
def test_single_direction_for_points(direction, axis):
    mesh = tet_mesh()
    generate_on_mesh(
        make_srf(1), mesh, points="points", direction=direction, seed=SEED
    )
    np.testing.assert_allclose(
        mesh.point_data["field"], expected_field(TET_POINTS[:, [axis]])
    )


def test_custom_name_is_used():
    mesh = tet_mesh()
    generate_on_mesh(make_srf(3), mesh, name="conductivity", seed=SEED)
    assert "field" not in mesh.cell_data
    np.testing.assert_allclose(
        mesh.cell_data["conductivity"][0], expected_field(TET_CENTROIDS)
    )


def test_seed_keyword_is_forwarded():
    mesh = tet_mesh()
    srf = make_srf(3)
    generate_on_mesh(srf, mesh, points="points", name="a", seed=1)
    generate_on_mesh(srf, mesh, points="points", name="b", seed=2)
    np.testing.assert_allclose(
        mesh.point_data["a"], expected_field(TET_POINTS, seed=1)
    )
    np.testing.assert_allclose(
        mesh.point_data["b"], expected_field(TET_POINTS, seed=2)
    )
    assert not np.allclose(mesh.point_data["a"], mesh.point_data["b"])


def test_mesh_geometry_is_not_changed():
    mesh = tet_mesh()
    generate_on_mesh(make_srf(2), mesh, direction="xz", seed=SEED)
    np.testing.assert_array_equal(mesh.points, TET_POINTS)
    np.testing.assert_array_equal(mesh.cells[0].data, TET_CELLS)


def test_several_fields_with_one_name_each():
    mesh = mixed_mesh()
    generate_on_mesh(
        make_krige(),
        mesh,
        points="points",
        direction="xy",
        name=["estimate", "variance"],
    )
    field, var = make_krige()(
        tuple(MIX_POINTS[:, :2].T), mesh_type="unstructured"
    )
    np.testing.assert_allclose(mesh.point_data["estimate"], field)
    np.testing.assert_allclose(mesh.point_data["variance"], var)


def test_too_few_names_get_digits_appended():
    mesh = mixed_mesh()
    generate_on_mesh(
        make_krige(), mesh, points="points", direction="xy", name="res"
    )
    keys = list(mesh.point_data)
    assert len(keys) == 2
    assert all(k.startswith("res") for k in keys)
    assert all(k == "res" or k[len("res") :].isdigit() for k in keys)
    assert any(k[len("res") :].isdigit() for k in keys)
    field, var = make_krige()(
        tuple(MIX_POINTS[:, :2].T), mesh_type="unstructured"
    )
    for expected in (field, var):
        assert any(np.allclose(mesh.point_data[k], expected) for k in keys)


@pytest.mark.parametrize("points", ["centroids", "points"])
def test_pyvista_mesh_stores_data(points):
    pv = pytest.importorskip("pyvista")
    vertices = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 6.0, 0.0], [9.0, 9.0, 0.0]]
    )
    faces = np.array([3, 0, 1, 2, 3, 1, 3, 2])
    mesh = pv.PolyData(vertices, faces)
    generate_on_mesh(
        make_srf(2), mesh, points=points, direction="xy", seed=SEED
    )
    if points == "points":
        coords = vertices[:, :2]
        data = mesh.point_data["field"]
    else:
        # ((0+3+0)/3, (0+0+6)/3) and ((3+9+0)/3, (0+9+6)/3)
        coords = np.array([[1.0, 2.0], [4.0, 5.0]])
        data = mesh.cell_data["field"]
    np.testing.assert_allclose(np.asarray(data), expected_field(coords))


# NOT SETTLED: the documentation has no Returns section (and ogs5py meshes get nothing stored), so what should the function return, and in what form when there are several fields?
# NOT SETTLED: "digits will be appended" does not say where numbering starts or which names get a digit, so for one name and two fields are the keys name/name1, name0/name1 or something else?
