# These tests check only the documented interface of stop(), not whether it stops a server.
# They never run its body: the documentation gives no safe, isolated way to set up a book
# or server, and a real call could stop a server running on this machine.
# A pass is therefore not evidence that stopping works or that the returned int is correct.

import inspect
import typing

import pytest

from backend.cli.background import (
    POLL_SECONDS,
    STOP_HEARD_SECONDS,
    STOP_WAIT_SECONDS,
    stop,
)


def test_parameters_are_exactly_the_documented_ones():
    # From the signature: heard_wait, stop_wait, poll
    assert list(inspect.signature(stop).parameters) == ["heard_wait", "stop_wait", "poll"]


def test_all_parameters_are_keyword_only():
    # The bare * in the signature makes all 3 parameters keyword-only
    kinds = [p.kind for p in inspect.signature(stop).parameters.values()]
    assert kinds == [inspect.Parameter.KEYWORD_ONLY] * 3


def test_positional_argument_is_rejected():
    # 0 positional parameters, so binding 1 positional argument fails
    with pytest.raises(TypeError):
        inspect.signature(stop).bind(1.0)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("heard_wait", STOP_HEARD_SECONDS),  # default named in the signature
        ("stop_wait", STOP_WAIT_SECONDS),  # default named in the signature
        ("poll", POLL_SECONDS),  # default named in the signature
    ],
)
def test_default_matches_documented_constant(name, expected):
    assert inspect.signature(stop).parameters[name].default == expected


def test_declared_return_type_is_int():
    # From the signature: -> int
    assert typing.get_type_hints(stop)["return"] is int


# NOT SETTLED: the meaning of the returned int is not given; which value means stopped, nothing was running, failed to stop, or left alone because it is a boot service?
