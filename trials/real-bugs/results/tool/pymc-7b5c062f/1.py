import numpy as np
import pymc as pm
import pytest

from pymc.model_graph import DimInfo, ModelGraph, NodeInfo, NodeType, Plate


def _members(plates):
    """Flatten plates into {variable name: (plate, node info)}, rejecting duplicates."""
    out = {}
    for plate in plates:
        for info in plate.variables:
            assert info.var.name not in out
            out[info.var.name] = (plate, info)
    return out


def _names_in(plate):
    return {info.var.name for info in plate.variables}


def test_returns_list_of_plate_objects():
    with pm.Model() as model:
        pm.Normal("a")
    plates = ModelGraph(model).get_plates()
    assert isinstance(plates, list)
    assert all(isinstance(p, Plate) for p in plates)
    assert all(isinstance(p.dim_info, DimInfo) for p in plates)
    assert all(isinstance(i, NodeInfo) for p in plates for i in p.variables)


def test_scalars_share_one_plate_with_empty_shape():
    with pm.Model() as model:
        pm.Normal("a")
        pm.HalfNormal("b")
    plates = ModelGraph(model).get_plates()
    # both shapes are () -> one group
    assert len(plates) == 1
    assert tuple(plates[0].dim_info.lengths) == ()
    assert tuple(plates[0].dim_info.names) == ()
    assert _names_in(plates[0]) == {"a", "b"}


def test_named_dim_groups_variables_together():
    with pm.Model(coords={"city": ["x", "y", "z"]}) as model:
        pm.Normal("a", dims="city")
        pm.Normal("b", dims="city")
    plates = ModelGraph(model).get_plates()
    # one dim "city" with 3 coordinate values -> one plate of length 3
    assert len(plates) == 1
    assert tuple(plates[0].dim_info.names) == ("city",)
    assert tuple(plates[0].dim_info.lengths) == (3,)
    assert _names_in(plates[0]) == {"a", "b"}


def test_different_shapes_give_different_plates():
    with pm.Model() as model:
        pm.Normal("s")
        pm.Normal("a", shape=3)
        pm.Normal("b", shape=5)
        pm.Normal("c", shape=3)
    plates = ModelGraph(model).get_plates()
    # shapes (), (3,), (5,) -> 3 groups
    assert len(plates) == 3
    by_lengths = {tuple(p.dim_info.lengths): _names_in(p) for p in plates}
    assert by_lengths == {(): {"s"}, (3,): {"a", "c"}, (5,): {"b"}}


def test_multidimensional_lengths_keep_axis_order():
    coords = {"group": range(2), "time": range(4)}
    with pm.Model(coords=coords) as model:
        pm.Normal("a", dims=("group", "time"))
        pm.Normal("b", dims=("time", "group"))
    members = _members(ModelGraph(model).get_plates())
    a_info = members["a"][0].dim_info
    b_info = members["b"][0].dim_info
    # a: (group=2, time=4)
    assert tuple(a_info.names) == ("group", "time")
    assert tuple(a_info.lengths) == (2, 4)
    # b: (time=4, group=2)
    assert tuple(b_info.names) == ("time", "group")
    assert tuple(b_info.lengths) == (4, 2)


def test_unnamed_multidimensional_shape():
    with pm.Model() as model:
        pm.Normal("a", shape=(2, 3))
    plates = ModelGraph(model).get_plates()
    assert len(plates) == 1
    # shape (2, 3) -> lengths (2, 3), one name slot per axis
    assert tuple(plates[0].dim_info.lengths) == (2, 3)
    assert len(plates[0].dim_info.names) == 2


def test_node_types_and_variables():
    with pm.Model() as model:
        x = pm.Data("x", np.arange(4.0))
        beta = pm.Normal("beta")
        mu = pm.Deterministic("mu", beta * x)
        pm.Normal("y", mu=mu, sigma=1.0, observed=np.zeros(4))
        pm.Potential("pot", -(beta**2))
    members = _members(ModelGraph(model).get_plates())
    assert set(members) == {"x", "beta", "mu", "y", "pot"}
    expected = {
        "x": NodeType.DATA,
        "beta": NodeType.FREE_RV,
        "mu": NodeType.DETERMINISTIC,
        "y": NodeType.OBSERVED_RV,
        "pot": NodeType.POTENTIAL,
    }
    for name, node_type in expected.items():
        plate, info = members[name]
        assert info.node_type == node_type
        assert info.var is model[name]
    # x, mu, y have 4 elements; beta and pot are scalars
    for name in ("x", "mu", "y"):
        assert tuple(members[name][0].dim_info.lengths) == (4,)
    for name in ("beta", "pot"):
        assert tuple(members[name][0].dim_info.lengths) == ()


def test_observed_and_data_with_named_dim():
    with pm.Model(coords={"obs": range(6)}) as model:
        x = pm.Data("x", np.zeros(6), dims="obs")
        pm.Normal("y", mu=x, observed=np.ones(6), dims="obs")
    plates = ModelGraph(model).get_plates()
    assert len(plates) == 1
    assert tuple(plates[0].dim_info.names) == ("obs",)
    # 6 coordinate values
    assert tuple(plates[0].dim_info.lengths) == (6,)
    assert _names_in(plates[0]) == {"x", "y"}


def test_plate_length_follows_updated_data():
    with pm.Model() as model:
        x = pm.Data("x", np.zeros(3))
        pm.Deterministic("d", x * 2)
    with model:
        pm.set_data({"x": np.zeros(7)})
    members = _members(ModelGraph(model).get_plates())
    # new data has 7 elements, so both shapes are (7,)
    assert tuple(members["x"][0].dim_info.lengths) == (7,)
    assert tuple(members["d"][0].dim_info.lengths) == (7,)


@pytest.mark.parametrize("selected, length", [("a", 2), ("b", 5)])
def test_var_names_excludes_unrelated_variables(selected, length):
    with pm.Model() as model:
        pm.Normal("a", shape=2)
        pm.Normal("b", shape=5)
    plates = ModelGraph(model).get_plates(var_names=[selected])
    assert len(plates) == 1
    assert _names_in(plates[0]) == {selected}
    assert tuple(plates[0].dim_info.lengths) == (length,)


# LOOKS WRONG: The docstring says it returns a dict mapping plate labels to sets of strings, but it should say a list of Plate objects holding DimInfo and NodeInfo, because the signature is list[Plate].
# LOOKS WRONG: It says plates are grouped by shape alone and are wrong when two plates share a shape, but I would expect grouping by dim names and lengths, because DimInfo carries both and can tell such plates apart.
# NOT SETTLED: With var_names, should the plates also include ancestors or descendants of the named variables, or only the named variables?
# NOT SETTLED: What should DimInfo.names hold for an axis given by shape without a named dim: None or a generated label?
