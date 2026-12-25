# The signature does not show how HeatPumpProfile is built, so _profile() ASSUMES that
# - HeatPumpProfile is a pydantic model defined in or imported into the thermal module,
# - its performance map is a list of point models,
# - each point gives heat in watts, or electric power in watts together with a COP.
# A failure raised inside _profile() means these assumptions or the filler values are wrong.
# It says nothing about whether max_heat_w is correct.
import typing

import numpy as np
import pytest
from pydantic import BaseModel

from akkudoktoreos.optimization.request.thermal import HeatPumpProfile, max_heat_w


def _models_in(annotation):
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _models_in(arg)]


def _is_heat(name):
    n = name.lower()
    return (
        ("heat" in n or "thermal" in n)
        and (n.endswith("_w") or "power" in n)
        and "electric" not in n
    )


def _is_electric(name):
    n = name.lower()
    return "electric" in n or n in ("power_w", "input_power_w")


def _filler(name, field, index):
    n = name.lower()
    if "cop" in n:
        return 3.0
    if "outdoor" in n or "outside" in n or "source" in n or "air" in n:
        return -15.0 + 5.0 * index
    if "flow" in n or "supply" in n or "sink" in n:
        return 35.0
    if "temp" in n:
        return -15.0 + 5.0 * index
    annotation = field.annotation
    if typing.get_origin(annotation) is typing.Literal:
        return typing.get_args(annotation)[0]
    if annotation is str:
        return "test"
    if annotation is bool:
        return False
    if annotation is int:
        return 1
    return 1.0


def _point(model, heat, index):
    fields = model.model_fields
    has_heat = any(_is_heat(name) for name in fields)
    has_electric = any(_is_electric(name) for name in fields)
    assert has_heat or (has_electric and any("cop" in name.lower() for name in fields)), (
        "test helper cannot find how a map point states its heat"
    )
    values = {}
    for name, field in fields.items():
        if _is_heat(name):
            values[name] = float(heat)
        elif _is_electric(name):
            values[name] = float(heat) / 3.0  # electric = heat / COP, with COP = 3
        elif field.is_required() or "cop" in name.lower():
            values[name] = _filler(name, field, index)
    return model(**values)


def _profile(heats):
    values = {}
    map_found = False
    for name, field in HeatPumpProfile.model_fields.items():
        models = _models_in(field.annotation)
        is_map = "map" in name.lower() or "point" in name.lower()
        if is_map and models and not map_found:
            values[name] = [_point(models[0], heat, i) for i, heat in enumerate(heats)]
            map_found = True
        elif field.is_required():
            values[name] = _filler(name, field, 0)
    assert map_found, "test helper cannot find the performance map field"
    return HeatPumpProfile(**values)


def test_returns_largest_heat_when_it_is_last():
    # max(3000, 5000, 8000) = 8000
    assert max_heat_w(_profile([3000.0, 5000.0, 8000.0])) == pytest.approx(8000.0)


def test_returns_largest_heat_when_it_is_first():
    # max(9000, 6000, 4000) = 9000
    assert max_heat_w(_profile([9000.0, 6000.0, 4000.0])) == pytest.approx(9000.0)


def test_returns_largest_heat_when_it_is_in_the_middle():
    # max(4000, 11000, 7000) = 11000; not the first, last, sum (22000) or mean (7333)
    assert max_heat_w(_profile([4000.0, 11000.0, 7000.0])) == pytest.approx(11000.0)


def test_single_point_map():
    # max(6500) = 6500
    assert max_heat_w(_profile([6500.0])) == pytest.approx(6500.0)


def test_repeated_largest_value_is_not_added_up():
    # max(7000, 7000, 2000) = 7000
    assert max_heat_w(_profile([7000.0, 7000.0, 2000.0])) == pytest.approx(7000.0)


def test_non_integer_heat_is_not_rounded():
    # max(1234.5, 4321.75) = 4321.75
    assert max_heat_w(_profile([1234.5, 4321.75])) == pytest.approx(4321.75)


def test_many_points():
    # heats = 2000, 2250, ..., 2000 + 250 * 7 = 3750
    heats = np.linspace(2000.0, 3750.0, 8)
    assert max_heat_w(_profile(heats.tolist())) == pytest.approx(3750.0)


def test_result_is_finite_number():
    # max(3000, 5000) = 5000
    result = max_heat_w(_profile([3000.0, 5000.0]))
    assert np.isfinite(result)
    assert result == pytest.approx(5000.0)


def test_changing_a_smaller_point_does_not_change_size():
    # max(1000, 8000) = 8000 and max(7999, 8000) = 8000
    assert max_heat_w(_profile([1000.0, 8000.0])) == pytest.approx(8000.0)
    assert max_heat_w(_profile([7999.0, 8000.0])) == pytest.approx(8000.0)


# NOT SETTLED: "heat in the performance map" with a defrost, should the size be the largest tabulated heat, or the largest heat after any defrost correction?
