import typing

import numpy as np
import pytest

from akkudoktoreos.optimization.request import thermal
from akkudoktoreos.optimization.request.thermal import max_heat_w

# NOTE: the fields of HeatPumpProfile were not part of the documentation given.
# The helper below locates the performance map's heat values by introspection,
# assuming a pydantic model whose heat field has "heat" or "thermal" in its name.
# model_construct() skips validation, so only the heat values matter.
# A "could not build profile" failure is a limitation of these tests, not
# evidence of a defect in max_heat_w.


def _strip(annotation):
    """Remove Annotated and Optional wrappers from a type annotation."""
    while True:
        args = typing.get_args(annotation)
        if typing.get_origin(annotation) is typing.Annotated:
            annotation = args[0]
        elif type(None) in args and len(args) == 2:
            annotation = next(a for a in args if a is not type(None))
        else:
            return annotation


def _is_model(tp):
    return isinstance(tp, type) and hasattr(tp, "model_fields")


def _is_heat_name(name):
    lower = name.lower()
    excluded = ("electric", "cop", "temp", "capacity_j", "defrost")
    return ("heat" in lower or "thermal" in lower) and not any(x in lower for x in excluded)


def _depth(tp):
    """Return how many sequence levels surround a float, or None if not numeric."""
    tp = _strip(tp)
    if tp in (float, int):
        return 0
    if typing.get_origin(tp) in (list, tuple):
        inner = _depth(typing.get_args(tp)[0])
        return None if inner is None else inner + 1
    return None


def _candidates(model, path=()):
    """Yield (path, kind, info) for every place that could hold the map's heat."""
    for name, field in model.model_fields.items():
        tp = _strip(field.annotation)
        if _is_model(tp):
            yield from _candidates(tp, path + ((name, model),))
            continue
        depth = _depth(tp)
        if depth in (1, 2) and _is_heat_name(name):
            yield path + ((name, model),), "grid", depth
        elif typing.get_origin(tp) in (list, tuple):
            point = _strip(typing.get_args(tp)[0])
            if _is_model(point):
                for key in point.model_fields:
                    if _is_heat_name(key):
                        yield path + ((name, model),), "points", (point, key)


def _build(rows):
    """Build a profile whose performance map holds the heat values in rows [W]."""
    cls = getattr(thermal, "HeatPumpProfile", None)
    found = list(_candidates(cls)) if _is_model(cls) else []
    if len(found) != 1:
        pytest.fail(f"could not build profile: {len(found)} candidate heat fields found")
    path, kind, info = found[0]
    flat = [v for row in rows for v in row]
    leaf = path[-1][0]

    if kind == "points":
        point, key = info
        scale = 0.001 if key.lower().endswith("_kw") else 1.0  # 1 kW = 1000 W
        value = [
            point.model_construct(
                **{
                    **{k: float(i) for k in point.model_fields},
                    key: v * scale,
                }
            )
            for i, v in enumerate(flat)
        ]
    else:
        scale = 0.001 if leaf.lower().endswith("_kw") else 1.0  # 1 kW = 1000 W
        if info == 2:
            value = [[v * scale for v in row] for row in rows]
        else:
            value = [v * scale for v in flat]

    for name, model in reversed(path):
        value = model.model_construct(**{name: value})
    return value


def test_returns_largest_value_of_the_map():
    profile = _build([[3000.0, 4500.0], [6000.0, 5200.0]])
    # max(3000, 4500, 6000, 5200) = 6000 W
    assert max_heat_w(profile) == pytest.approx(6000.0)


@pytest.mark.parametrize(
    "rows",
    [
        [[9000.0, 4000.0], [5000.0, 6000.0]],  # largest first
        [[4000.0, 9000.0], [5000.0, 6000.0]],  # end of first row
        [[4000.0, 5000.0], [9000.0, 6000.0]],  # start of last row
        [[4000.0, 5000.0], [6000.0, 9000.0]],  # largest last
    ],
)
def test_finds_the_maximum_at_any_position(rows):
    # the set of values is {4000, 5000, 6000, 9000}, so the maximum is 9000 W
    assert max_heat_w(_build(rows)) == pytest.approx(9000.0)


def test_single_operating_point():
    # the only value is also the largest: 7300 W
    assert max_heat_w(_build([[7300.0]])) == pytest.approx(7300.0)


def test_equal_values():
    # max(5000, 5000, 5000, 5000) = 5000 W
    assert max_heat_w(_build([[5000.0, 5000.0], [5000.0, 5000.0]])) == pytest.approx(5000.0)


def test_fractional_values_are_not_rounded():
    # max(4321.25, 4321.75, 1000.5, 2000.5) = 4321.75 W
    profile = _build([[4321.25, 4321.75], [1000.5, 2000.5]])
    assert max_heat_w(profile) == pytest.approx(4321.75)


def test_result_is_a_finite_number():
    result = max_heat_w(_build([[2000.0, 3000.0], [4000.0, 3500.0]]))
    assert np.isfinite(result)
    # max(2000, 3000, 4000, 3500) = 4000 W
    assert float(result) == pytest.approx(4000.0)


def test_many_points_match_numpy_maximum():
    rng = np.random.default_rng(0)
    values = rng.uniform(1000.0, 15000.0, size=(6, 8))
    # by definition the size is the largest entry of the 6 x 8 map
    assert max_heat_w(_build(values.tolist())) == pytest.approx(float(np.max(values)))
