# These tests check only the call interface. They are NOT evidence that stop() stops a server correctly.
# The documentation gives no return values and no way to isolate "this book's server", so calling
# stop() for real could terminate a live process, and any expected result would be a guess.
import inspect

import pytest

from backend.cli import background
from backend.cli.background import stop


def test_stop_parameters_are_exactly_the_documented_ones():
    # documented: heard_wait, stop_wait, poll
    assert list(inspect.signature(stop).parameters) == ["heard_wait", "stop_wait", "poll"]


def test_stop_parameters_are_keyword_only():
    # the bare "*" in the signature makes all 3 parameters keyword-only
    kinds = [p.kind for p in inspect.signature(stop).parameters.values()]
    assert kinds == [inspect.Parameter.KEYWORD_ONLY] * 3


def test_stop_defaults_are_the_named_constants():
    params = inspect.signature(stop).parameters
    assert params["heard_wait"].default == background.STOP_HEARD_SECONDS  # documented default
    assert params["stop_wait"].default == background.STOP_WAIT_SECONDS  # documented default
    assert params["poll"].default == background.POLL_SECONDS  # documented default


def test_stop_is_annotated_to_return_int():
    # "-> int"; the annotation is the string "int" if evaluation is postponed
    assert inspect.signature(stop).return_annotation in (int, "int")


def test_stop_rejects_positional_arguments():
    # 0 positional parameters are allowed, so binding fails before the body can run
    with pytest.raises(TypeError):
        stop(1.0)


# NOT SETTLED: the meaning of the returned int is not stated; which value is returned when the server is stopped, when none is running, and when it does not stop within the wait?
# NOT SETTLED: "except as a boot service" does not say what happens then; should stop() leave the service running and return nonzero, or return 0 and only report it?
