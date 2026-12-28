import numpy as np
import pymc as pm

from pymc.model_graph import DimInfo, ModelGraph, NodeInfo, NodeType, Plate


def _by_lengths(plates):
    result = {}
    for plate in plates:
        key = tuple(plate.dim_info.lengths)
        assert key not in result, f"two plates with shape {key}"
        result[key] = plate
    return result


def _names(plate):
    return sorted(info.var.name for info in plate.variables)


def test_returns_list_of_plate_objects():
    with pm.Model(coords={"city": ["a", "b", "c"]}) as model:
        pm.Normal("x", dims="city")

    plates = ModelGraph(model).get_plates()

    assert isinstance(plates, list)
    assert len(plates) == 1  # one variable, so one shape
    assert isinstance(plates[0], Plate)
    assert isinstance(plates[0].dim_info, DimInfo)
    assert all(isinstance(info, NodeInfo) for info in plates[0].variables)


def test_named_dim_gives_name_and_length():
    with pm.Model(coords={"city": ["a", "b", "c"]}) as model:
        pm.Normal("x", dims="city")

    (plate,) = ModelGraph(model).get_plates()

    assert tuple(plate.dim_info.names) == ("city",)
    assert tuple(plate.dim_info.lengths) == (3,)  # 3 coordinate values
    assert _names(plate) == ["x"]
    assert plate.variables[0].var is model["x"]


def test_variables_with_same_dims_share_a_plate():
    with pm.Model(coords={"city": ["a", "b", "c"]}) as model:
        pm.Normal("x", dims="city")
        pm.HalfNormal("s", dims="city")

    (plate,) = ModelGraph(model).get_plates()

    assert tuple(plate.dim_info.lengths) == (3,)  # both have 3 cities
    assert _names(plate) == ["s", "x"]


def test_different_shapes_give_different_plates():
    coords = {"city": ["a", "b", "c"], "year": [1, 2, 3, 4]}
    with pm.Model(coords=coords) as model:
        pm.Normal("x", dims="city")
        pm.Normal("y", dims="year")
        pm.Normal("z", dims=("city", "year"))

    plates = _by_lengths(ModelGraph(model).get_plates())

    assert set(plates) == {(3,), (4,), (3, 4)}  # city=3, year=4, city x year
    assert _names(plates[(3,)]) == ["x"]
    assert _names(plates[(4,)]) == ["y"]
    assert _names(plates[(3, 4)]) == ["z"]
    assert tuple(plates[(3,)].dim_info.names) == ("city",)
    assert tuple(plates[(4,)].dim_info.names) == ("year",)
    assert tuple(plates[(3, 4)].dim_info.names) == ("city", "year")


def test_scalars_are_grouped_under_empty_shape():
    with pm.Model() as model:
        pm.Normal("mu")
        pm.HalfNormal("sigma")

    (plate,) = ModelGraph(model).get_plates()

    assert tuple(plate.dim_info.lengths) == ()  # scalar shape has no axes
    assert tuple(plate.dim_info.names) == ()  # no axes, so no names
    assert _names(plate) == ["mu", "sigma"]


def test_unnamed_dimension_has_none_name():
    with pm.Model() as model:
        pm.Normal("x", shape=5)

    (plate,) = ModelGraph(model).get_plates()

    assert tuple(plate.dim_info.names) == (None,)  # one axis without a name
    assert tuple(plate.dim_info.lengths) == (5,)  # shape=5


def test_length_one_axis_is_distinct_from_scalar():
    with pm.Model() as model:
        pm.Normal("scalar")
        pm.Normal("vector", shape=1)

    plates = _by_lengths(ModelGraph(model).get_plates())

    assert set(plates) == {(), (1,)}  # shape () differs from shape (1,)
    assert _names(plates[()]) == ["scalar"]
    assert _names(plates[(1,)]) == ["vector"]


def test_unnamed_multidimensional_shapes_are_not_flattened():
    with pm.Model() as model:
        pm.Normal("a", shape=(2, 3))
        pm.Normal("b", shape=(3, 2))
        pm.Normal("c", shape=6)

    plates = _by_lengths(ModelGraph(model).get_plates())

    # all have 6 elements, but the shapes differ
    assert set(plates) == {(2, 3), (3, 2), (6,)}
    assert _names(plates[(2, 3)]) == ["a"]
    assert _names(plates[(3, 2)]) == ["b"]
    assert _names(plates[(6,)]) == ["c"]


def test_node_types_and_membership():
    coords = {"obs": range(4)}
    with pm.Model(coords=coords) as model:
        data = pm.Data("data", np.zeros(4), dims="obs")
        mu = pm.Normal("mu")
        det = pm.Deterministic("det", mu + data, dims="obs")
        pm.Normal("y", mu=det, observed=np.ones(4), dims="obs")
        pm.Potential("pot", -(mu**2))

    plates = _by_lengths(ModelGraph(model).get_plates())

    assert set(plates) == {(), (4,)}  # scalars, and the 4 observations
    types = {
        shape: {info.var.name: info.node_type for info in plate.variables}
        for shape, plate in plates.items()
    }
    assert types[()] == {"mu": NodeType.FREE_RV, "pot": NodeType.POTENTIAL}
    assert types[(4,)] == {
        "data": NodeType.DATA,
        "det": NodeType.DETERMINISTIC,
        "y": NodeType.OBSERVED_RV,
    }


def test_each_variable_appears_exactly_once():
    with pm.Model(coords={"city": ["a", "b", "c"]}) as model:
        mu = pm.Normal("mu")
        x = pm.Normal("x", mu=mu, dims="city")
        pm.Deterministic("d", x * 2, dims="city")

    plates = ModelGraph(model).get_plates()
    all_names = sorted(info.var.name for plate in plates for info in plate.variables)

    assert all_names == ["d", "mu", "x"]  # 3 model variables, each once


def test_var_names_restricts_to_selected_independent_variable():
    with pm.Model() as model:
        pm.Normal("a", shape=2)
        pm.Normal("b", shape=7)

    (plate,) = ModelGraph(model).get_plates(var_names=["b"])

    assert tuple(plate.dim_info.lengths) == (7,)  # only b, which has shape 7
    assert _names(plate) == ["b"]


# LOOKS WRONG: the Returns section states a dict mapping plate labels to sets of strings, I would expect a list of Plate objects holding DimInfo and NodeInfo, because the signature says list[Plate].
# NOT SETTLED: "groups by shape" suggests equal lengths merge, while DimInfo also carries names; should different dims of the same length (e.g. city=3 and fruit=3) share one plate?
# NOT SETTLED: var_names has no description; should get_plates(var_names=[child]) also include the child's ancestors or descendants?
