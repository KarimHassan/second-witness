import collections

import attr
import pytest

from attr._funcs import asdict
from attr.exceptions import NotAnAttrsClassError


@attr.s
class Point:
    x = attr.ib()
    y = attr.ib()


@attr.s
class Holder:
    value = attr.ib()


def test_flat_instance_returns_names_and_values():
    result = asdict(Point(1, 2))
    # attributes x=1, y=2
    assert result == {"x": 1, "y": 2}
    assert type(result) is dict


def test_recurses_into_nested_attrs_instance_by_default():
    result = asdict(Holder(Point(1, 2)))
    # value -> Point(1, 2) -> {"x": 1, "y": 2}
    assert result == {"value": {"x": 1, "y": 2}}


def test_recurse_false_keeps_nested_instance():
    point = Point(1, 2)
    result = asdict(Holder(point), recurse=False)
    # no recursion, so the value is the original object
    assert result["value"] is point


def test_recurses_into_instances_in_list():
    result = asdict(Holder([Point(1, 2), Point(3, 4)]))
    # each element is converted to its own dict
    assert result == {"value": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]}


def test_recurses_into_instances_in_dict_values():
    result = asdict(Holder({"a": Point(1, 2)}))
    # "a" -> {"x": 1, "y": 2}
    assert result == {"value": {"a": {"x": 1, "y": 2}}}


def test_tuple_converted_to_list_by_default():
    result = asdict(Holder((1, 2, 3)))
    # tuple (1, 2, 3) -> list [1, 2, 3]
    assert result["value"] == [1, 2, 3]
    assert type(result["value"]) is list


def test_set_converted_to_list_by_default():
    result = asdict(Holder({3, 1, 2}))
    assert type(result["value"]) is list
    # same elements, order of a set is arbitrary
    assert sorted(result["value"]) == [1, 2, 3]


@pytest.mark.parametrize("collection", [(1, 2), {1, 2}, [1, 2]])
def test_retain_collection_types_keeps_type(collection):
    result = asdict(Holder(collection), retain_collection_types=True)
    # type and contents are unchanged
    assert type(result["value"]) is type(collection)
    assert result["value"] == collection


def test_retain_collection_types_still_recurses():
    result = asdict(Holder((Point(1, 2),)), retain_collection_types=True)
    # tuple stays a tuple, its element becomes a dict
    assert result == {"value": ({"x": 1, "y": 2},)}
    assert type(result["value"]) is tuple


def test_tuple_dict_key_serialized_as_tuple():
    result = asdict(Holder({(1, 2): "a"}))
    # key (1, 2) -> tuple (1, 2)
    assert result == {"value": {(1, 2): "a"}}


def test_frozenset_dict_key_serialized_as_tuple():
    result = asdict(Holder({frozenset([1]): "a"}))
    # collection key frozenset({1}) -> tuple (1,)
    assert result == {"value": {(1,): "a"}}


def test_filter_receives_attribute_and_value():
    seen = []

    def keep_all(attribute, value):
        assert isinstance(attribute, attr.Attribute)
        seen.append((attribute.name, value))
        return True

    result = asdict(Point(1, 2), filter=keep_all)
    # one call per attribute: ("x", 1), ("y", 2)
    assert sorted(seen) == [("x", 1), ("y", 2)]
    assert result == {"x": 1, "y": 2}


def test_filter_drops_attribute():
    result = asdict(Point(1, 2), filter=lambda a, v: a.name != "x")
    # x dropped, y=2 remains
    assert result == {"y": 2}


def test_filter_applies_to_nested_instances():
    result = asdict(Holder(Point(1, 2)), filter=lambda a, v: a.name != "y")
    # nested y dropped, nested x=1 remains
    assert result == {"value": {"x": 1}}


def test_dict_factory_used_for_outer_and_nested():
    result = asdict(Holder(Point(1, 2)), dict_factory=collections.OrderedDict)
    assert type(result) is collections.OrderedDict
    assert type(result["value"]) is collections.OrderedDict
    # value -> x=1, y=2
    assert result["value"] == collections.OrderedDict([("x", 1), ("y", 2)])


def test_value_serializer_replaces_attribute_values():
    result = asdict(Point(1, 2), value_serializer=lambda i, f, v: v * 10)
    # 1*10 = 10, 2*10 = 20
    assert result == {"x": 10, "y": 20}


def test_value_serializer_receives_instance_and_field():
    point = Point(1, 2)
    seen = {}

    def record(inst, field, value):
        seen[field.name] = (inst, value)
        return value

    asdict(point, value_serializer=record)
    assert set(seen) == {"x", "y"}
    assert seen["x"][0] is point
    assert seen["y"][0] is point
    # values are x=1, y=2
    assert (seen["x"][1], seen["y"][1]) == (1, 2)


def test_value_serializer_applies_to_dict_keys_and_values():
    def upper(inst, field, value):
        return value.upper() if isinstance(value, str) else value

    result = asdict(Holder({"key": "val"}), value_serializer=upper)
    # "key" -> "KEY", "val" -> "VAL"
    assert result == {"value": {"KEY": "VAL"}}


def test_value_serializer_runs_after_filter():
    seen = []

    def record(inst, field, value):
        seen.append(value)
        return value

    result = asdict(
        Point(1, 2),
        filter=lambda a, v: a.name != "x",
        value_serializer=record,
    )
    # x=1 is filtered out first, so only y=2 reaches the hook
    assert seen == [2]
    assert result == {"y": 2}


def test_non_attrs_instance_raises():
    with pytest.raises(NotAnAttrsClassError):
        asdict(object())


# LOOKS WRONG: the error is raised "if *cls* is not an attrs class", I would expect "if the class of *inst*", because the function has no cls parameter.

# NOT SETTLED: value_serializer gets "the current instance, field and value" even for dict keys and values, so what instance and field should it receive for those?
