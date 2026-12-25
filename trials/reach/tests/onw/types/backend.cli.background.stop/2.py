# These tests check only the interface of stop(). They are NOT evidence that it
# stops a server correctly. The documentation gives no return code for any
# outcome and no way to set up or identify a server, so stop() is never called.
# Calling it blind could also stop a real server on the machine running the tests.
import inspect
import typing

import pytest

from backend.cli import background


def _parameters():
    return inspect.signature(background.stop).parameters


def test_parameters_are_the_documented_three():
    # Signature lists heard_wait, stop_wait, poll, in that order.
    assert list(_parameters()) == ["heard_wait", "stop_wait", "poll"]


@pytest.mark.parametrize("name", ["heard_wait", "stop_wait", "poll"])
def test_parameter_is_keyword_only(name):
    # The bare "*" in the signature makes every parameter keyword-only.
    assert _parameters()[name].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    "name, constant",
    [
        ("heard_wait", "STOP_HEARD_SECONDS"),
        ("stop_wait", "STOP_WAIT_SECONDS"),
        ("poll", "POLL_SECONDS"),
    ],
)
def test_default_matches_named_constant(name, constant):
    # Expected default is the constant named in the signature.
    assert _parameters()[name].default == getattr(background, constant)


def test_positional_arguments_are_rejected():
    # Zero positional parameters are allowed, so binding one must fail.
    # bind() checks the call without running stop().
    with pytest.raises(TypeError):
        inspect.signature(background.stop).bind(1.0)


def test_return_annotation_is_int():
    # Signature says "-> int".
    assert typing.get_type_hints(background.stop)["return"] is int


# NOT SETTLED: the returned int is undefined; what should stop() return when it stops the server, finds none running, finds only a boot service, or times out?
# NOT SETTLED: "this book's server" has no stated definition; how is the book identified (working directory, config, environment), and how is its server found?
