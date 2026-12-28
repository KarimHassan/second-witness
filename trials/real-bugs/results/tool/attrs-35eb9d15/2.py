import collections

import attr
import pytest

from attr._funcs import asdict


@attr.s
class Point:
    x = attr.ib()
    y = attr.ib()


@attr.s
class Box:
    content = attr.ib()


def test_flat_instance_returns_attribute_values():
    result = asdict(Point(1, 2))
    # attributes x=1 and y=2 -> {"x": 1, "y": 2}
    assert result == {"x": 1, "y": 2}
    assert type(result) is dict


def test_does_not_modify_instance():
    content = (1, 2)
    inst = Box(content)
    asdict(inst)
    # conversion applies to the output only, so the attribute stays the same object
    assert inst.content is content


def test_recurses_into_nested_attrs_by_default():
    result = asdict(Box(Point(1, 2)))
    # Point(1, 2) -> {"x": 1, "y": 2}, stored under "content"
    assert result == {"content": {"x": 1, "y": 2}}


def test_recurses_through_several_levels():
    result = asdict(Box(Box(Point(3, 4))))
    # two Box layers around {"x": 3, "y": 4}
    assert result == {"content": {"content": {"x": 3, "y": 4}}}


def test_recurse_false_keeps_nested_instance():
    point = Point(1, 2)
    result = asdict(Box(point), recurse=False)
    # no recursion -> the value is the Point itself
    assert result["content"] is point


@pytest.mark.parametrize("value", [(1, 2), {1, 2}])
def test_recurse_false_keeps_collection_type(value):
    result = asdict(Box(value), recurse=False)
    # retain_collection_types only matters when recursing; raw value is returned
    assert type(result["content"]) is type(value)
    assert result["content"] == value


def test_tuple_becomes_list_by_default():
    result = asdict(Box((1, 2, 3)))
    # tuple (1, 2, 3) -> list [1, 2, 3]
    assert type(result["content"]) is list
    assert result["content"] == [1, 2, 3]


def test_set_becomes_list_by_default():
    result = asdict(Box({1, 2, 3}))
    # set {1, 2, 3} -> list with the same three elements, order unspecified
    assert type(result["content"]) is list
    assert sorted(result["content"]) == [1, 2, 3]


@pytest.mark.parametrize("value", [(1, 2, 3), {1, 2, 3}, [1, 2, 3]])
def test_retain_collection_types(value):
    result = asdict(Box(value), retain_collection_types=True)
    # type and elements are both retained
    assert type(result["content"]) is type(value)
    assert result["content"] == value


def test_recurses_into_attrs_inside_list():
    result = asdict(Box([Point(1, 2), Point(3, 4)]))
    # each Point becomes its own dict, in list order
    assert result == {"content": [{"x": 1, "y": 2}, {"x": 3, "y": 4}]}


def test_recurses_into_attrs_inside_retained_tuple():
    result = asdict(Box((Point(1, 2),)), retain_collection_types=True)
    # a one-element tuple holding {"x": 1, "y": 2}
    assert result == {"content": ({"x": 1, "y": 2},)}


def test_recurses_into_attrs_dict_values():
    result = asdict(Box({"a": Point(1, 2)}))
    # key "a" is kept, the Point value becomes a dict
    assert result == {"content": {"a": {"x": 1, "y": 2}}}


def test_tuple_dict_key_is_serialized_as_tuple():
    result = asdict(Box({(1, 2): "v"}))
    # collection key (1, 2) -> tuple (1, 2)
    assert result == {"content": {(1, 2): "v"}}


def test_frozenset_dict_key_is_serialized_as_tuple():
    result = asdict(Box({frozenset([1]): "v"}))
    # collection key frozenset({1}) -> tuple (1,)
    assert result == {"content": {(1,): "v"}}


def test_filter_drops_attributes():
    result = asdict(Point(1, 2), filter=lambda a, v: a.name != "x")
    # x is dropped, leaving only y=2
    assert result == {"y": 2}


def test_filter_receives_attribute_and_value():
    seen = []

    def keep(attribute, value):
        seen.append((attribute, value))
        return True

    result = asdict(Point(1, 2), filter=keep)
    fields = attr.fields(Point)
    # one call per attribute: (x, 1) and (y, 2)
    assert (fields.x, 1) in seen
    assert (fields.y, 2) in seen
    assert result == {"x": 1, "y": 2}


def test_filter_can_select_by_value():
    result = asdict(Point(1, None), filter=lambda a, v: v is not None)
    # y is None, so only x=1 remains
    assert result == {"x": 1}


def test_filter_applies_to_nested_instances():
    result = asdict(
        Box([Point(1, 2), Point(3, 4)]), filter=lambda a, v: a.name != "x"
    )
    # x is dropped from both points: y=2 and y=4 remain
    assert result == {"content": [{"y": 2}, {"y": 4}]}


def test_dict_factory_sets_return_type():
    result = asdict(Point(1, 2), dict_factory=collections.OrderedDict)
    # return type is that of the factory
    assert type(result) is collections.OrderedDict
    assert dict(result) == {"x": 1, "y": 2}


def test_dict_factory_used_for_nested_instances():
    result = asdict(Box(Point(1, 2)), dict_factory=collections.OrderedDict)
    # the nested dictionary is also produced by the factory
    assert type(result["content"]) is collections.OrderedDict
    assert dict(result["content"]) == {"x": 1, "y": 2}


def test_value_serializer_replaces_attribute_values():
    def times_ten(instance, field, value):
        return value * 10

    result = asdict(Point(1, 2), value_serializer=times_ten)
    # x: 1 * 10 = 10, y: 2 * 10 = 20
    assert result == {"x": 10, "y": 20}


def test_value_serializer_receives_instance_and_field():
    inst = Point(1, 2)
    calls = []

    def record(instance, field, value):
        calls.append((instance, field, value))
        return value

    asdict(inst, value_serializer=record)
    fields = attr.fields(Point)
    # one call for each of the two attributes
    assert len(calls) == 2
    assert all(call[0] is inst for call in calls)
    assert (inst, fields.x, 1) in calls
    assert (inst, fields.y, 2) in calls


def test_value_serializer_is_called_for_dict_keys_and_values():
    def upper(instance, field, value):
        return value.upper() if isinstance(value, str) else value

    result = asdict(Box({"key": "val"}), value_serializer=upper)
    # "key" -> "KEY", "val" -> "VAL"
    assert result == {"content": {"KEY": "VAL"}}


def test_value_serializer_runs_after_filter():
    seen = []

    def record(instance, field, value):
        seen.append(value)
        return value

    result = asdict(
        Point(1, 2),
        filter=lambda a, v: a.name != "x",
        value_serializer=record,
    )
    # x=1 is filtered out first, so the hook only sees y=2
    assert seen == [2]
    assert result == {"y": 2}


def test_filter_sees_value_before_serializer():
    result = asdict(
        Point(1, 2),
        filter=lambda a, v: v < 5,
        value_serializer=lambda i, f, v: v * 10,
    )
    # filter first: 1 < 5 and 2 < 5 keep both; then 1*10 = 10, 2*10 = 20
    assert result == {"x": 10, "y": 20}


@pytest.mark.parametrize("value", [1, "text", object()])
def test_non_attrs_instance_raises(value):
    with pytest.raises(attr.exceptions.NotAnAttrsClassError):
        asdict(value)


# LOOKS WRONG: "Raises ... If *cls* is not an *attrs* class", I would expect "If *inst* is not an instance of an *attrs* class", because the function has no cls parameter.
# LOOKS WRONG: filter decides on "an attribute or element", I would expect attributes only or a stated element signature, because filter takes an attrs.Attribute and a plain collection element has none.
# LOOKS WRONG: collection dict keys becoming tuples is marked "versionadded:: 21.3.0", I would expect "versionchanged", because it describes changed behaviour and not a new parameter or function.

# NOT SETTLED: value_serializer is called for dict keys and values, so what instance and field does it receive for them, and is it also called for list, tuple and set elements?
# NOT SETTLED: only tuple and set are named for conversion to list, so should a frozenset or other collection value become a list, and keep its type under retain_collection_types=True?
