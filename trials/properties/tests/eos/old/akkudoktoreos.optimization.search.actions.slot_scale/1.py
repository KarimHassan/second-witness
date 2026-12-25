# Limitation: the documentation does not describe how to build a PlanningProblem.
# The helper below builds one from its constructor's type annotations, using
# placeholder values. If it cannot, the tests fail rather than skip.
# The slot 0 fraction has no stated formula, so only its range is tested.
import dataclasses
import enum
import inspect
import types
import typing
from datetime import datetime, timezone

import numpy as np
import pytest

from akkudoktoreos.optimization.search.actions import slot_scale


def _value(annotation, n):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        if type(None) in args:
            return None
        return _value(args[0], n)
    if annotation is np.ndarray or origin is np.ndarray:
        return np.ones(n)
    if annotation is bool:
        return False
    if annotation is int:
        return n
    if annotation is float:
        return 1.0
    if annotation is str:
        return "x"
    if annotation is datetime:
        return datetime(2025, 1, 1, tzinfo=timezone.utc)
    if origin is not None and isinstance(origin, type):
        return origin()
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return next(iter(annotation))
    if dataclasses.is_dataclass(annotation):
        return _build(annotation, n)
    pytest.fail(f"Cannot construct a test input for annotation {annotation!r}")


def _build(cls, n):
    hints = typing.get_type_hints(cls.__init__)
    kwargs = {}
    for name, parameter in inspect.signature(cls).parameters.items():
        variadic = parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
        if variadic or parameter.default is not parameter.empty:
            continue
        kwargs[name] = _value(hints.get(name, parameter.annotation), n)
    return cls(**kwargs)


def _scale(n):
    cls = typing.get_type_hints(slot_scale)["problem"]
    return slot_scale(_build(cls, n))


@pytest.mark.parametrize("n", [1, 2, 24, 96])
def test_returns_one_value_per_slot(n):
    result = _scale(n)
    assert isinstance(result, np.ndarray)
    assert result.shape == (n,)  # one entry for each of the n slots


@pytest.mark.parametrize("n", [2, 24, 96])
def test_later_slots_are_fully_simulated(n):
    result = _scale(n)
    # only slot 0 may be below 1, and a whole slot is 1, so slots 1..n-1 are 1
    np.testing.assert_allclose(result[1:], np.ones(n - 1))


@pytest.mark.parametrize("n", [1, 24, 96])
def test_first_slot_is_a_fraction_of_a_slot(n):
    result = _scale(n)
    # a part of a slot lies between none (0) and all of it (1)
    assert 0.0 <= result[0] <= 1.0


# NOT SETTLED: the fraction simulated in slot 0 has no formula; which PlanningProblem values (start time, slot duration or other) determine it, and how?
