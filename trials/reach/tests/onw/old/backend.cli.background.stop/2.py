import inspect

import pytest

from backend.cli import background

# These tests check the interface of stop() only. They do NOT show that it stops
# a server or returns the right value. The documentation gives no return codes
# and no way to set up an isolated server, and calling stop() without that could
# stop a real one.


@pytest.mark.parametrize(
    "name, constant",
    [
        ("heard_wait", "STOP_HEARD_SECONDS"),
        ("stop_wait", "STOP_WAIT_SECONDS"),
        ("poll", "POLL_SECONDS"),
    ],
)
def test_stop_default_matches_named_constant(name, constant):
    parameter = inspect.signature(background.stop).parameters[name]
    # expected: the module constant named in the signature (no arithmetic)
    assert parameter.default == getattr(background, constant)


def test_stop_parameters_are_the_three_documented_keyword_only_ones():
    parameters = inspect.signature(background.stop).parameters
    # expected: heard_wait, stop_wait, poll = 3 parameters, all after "*"
    assert list(parameters) == ["heard_wait", "stop_wait", "poll"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())


def test_stop_rejects_positional_arguments():
    # "*" allows 0 positional arguments; binding checks this without running stop()
    with pytest.raises(TypeError):
        inspect.signature(background.stop).bind(1.0)


def test_stop_is_annotated_to_return_int():
    annotation = inspect.signature(background.stop).return_annotation
    # expected: int, or "int" if annotations are postponed
    assert annotation in (int, "int")


# NOT SETTLED: return value, what int should stop() return when the server is stopped, when none is running, when it does not stop within the wait, and when it runs as a boot service?
