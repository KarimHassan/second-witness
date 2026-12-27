import numpy as np
import pytest

from control.nlsys import InterconnectedSystem, NonlinearIOSystem


def make_sys(name, inputs, outputs):
    """Static subsystem; only its signal names matter for these tests."""
    noutputs = len(outputs)
    return NonlinearIOSystem(
        None, lambda t, x, u, params: np.zeros(noutputs),
        inputs=inputs, outputs=outputs, states=0, name=name)


def make_series(connections, inplist, outlist):
    a = make_sys("a", ["u"], ["y"])
    b = make_sys("b", ["v"], ["z"])
    return InterconnectedSystem(
        [a, b], connections=connections, inplist=inplist, outlist=outlist)


def make_mimo(connections, inplist, outlist):
    a = make_sys("a", ["u0", "u1"], ["y0", "y1"])
    b = make_sys("b", ["v0", "v1"], ["z0", "z1"])
    return InterconnectedSystem(
        [a, b], connections=connections, inplist=inplist, outlist=outlist)


def test_fully_used_series_has_no_unused_signals():
    sys = make_series([["b.v", "a.y"]], ["a.u"], ["b.z"])
    unused_inputs, unused_outputs = sys.unused_signals()
    assert unused_inputs == {}   # a.u from system input, b.v from a.y
    assert unused_outputs == {}  # a.y feeds b.v, b.z is system output


def test_partially_connected_mimo_reports_indices_and_names():
    sys = make_mimo([["b.v1", "a.y0"]], ["a.u1"], ["b.z0"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # inputs {a.u0, a.u1, b.v0, b.v1} minus driven {a.u1, b.v1}
    assert unused_inputs == {(0, 0): "a.u0", (1, 0): "b.v0"}
    # outputs {a.y0, a.y1, b.z0, b.z1} minus consumed {a.y0, b.z0}
    assert unused_outputs == {(0, 1): "a.y1", (1, 1): "b.z1"}


def test_nothing_connected_reports_every_signal():
    sys = make_mimo([], [], [])
    unused_inputs, unused_outputs = sys.unused_signals()
    # 2 systems * 2 inputs = 4 unused inputs
    assert unused_inputs == {
        (0, 0): "a.u0", (0, 1): "a.u1", (1, 0): "b.v0", (1, 1): "b.v1"}
    # 2 systems * 2 outputs = 4 unused outputs
    assert unused_outputs == {
        (0, 0): "a.y0", (0, 1): "a.y1", (1, 0): "b.z0", (1, 1): "b.z1"}


def test_negated_connection_counts_as_used():
    sys = make_series([["b.v", "-a.y"]], ["a.u"], ["b.z"])
    unused_inputs, unused_outputs = sys.unused_signals()
    assert unused_inputs == {}   # b.v = -a.y is still driven
    assert unused_outputs == {}  # a.y is still consumed


def test_summed_outputs_are_all_used():
    sys = make_mimo([["b.v0", "a.y0", "a.y1"]], [], [])
    unused_inputs, unused_outputs = sys.unused_signals()
    # driven: only b.v0 = a.y0 + a.y1
    assert unused_inputs == {(0, 0): "a.u0", (0, 1): "a.u1", (1, 1): "b.v1"}
    # consumed: a.y0 and a.y1
    assert unused_outputs == {(1, 0): "b.z0", (1, 1): "b.z1"}


def test_output_fanned_out_to_several_inputs():
    sys = make_mimo([["b.v0", "a.y0"], ["b.v1", "a.y0"]], [], [])
    unused_inputs, unused_outputs = sys.unused_signals()
    # driven: b.v0, b.v1
    assert unused_inputs == {(0, 0): "a.u0", (0, 1): "a.u1"}
    # consumed: a.y0 only
    assert unused_outputs == {(0, 1): "a.y1", (1, 0): "b.z0", (1, 1): "b.z1"}


def test_output_used_only_as_system_output_is_used():
    sys = make_series([], [], ["a.y"])
    unused_inputs, unused_outputs = sys.unused_signals()
    assert unused_inputs == {(0, 0): "a.u", (1, 0): "b.v"}  # none driven
    assert unused_outputs == {(1, 0): "b.z"}                # a.y is exported


def test_third_subsystem_uses_its_own_index():
    a = make_sys("a", ["u"], ["y"])
    b = make_sys("b", ["v"], ["z"])
    c = make_sys("c", ["p", "q"], ["r", "s"])
    sys = InterconnectedSystem(
        [a, b, c], connections=[["b.v", "a.y"], ["c.p", "b.z"]],
        inplist=["a.u"], outlist=["c.r"])
    unused_inputs, unused_outputs = sys.unused_signals()
    assert unused_inputs == {(2, 1): "c.q"}   # third system, second input
    assert unused_outputs == {(2, 1): "c.s"}  # third system, second output


def test_second_call_is_repeatable():
    sys = make_mimo([["b.v1", "a.y0"]], ["a.u1"], ["b.z0"])
    first = sys.unused_signals()
    second = sys.unused_signals()
    assert first == second


def test_second_call_after_set_connect_map():
    sys = make_series([["b.v", "a.y"]], ["a.u"], ["b.z"])
    assert sys.unused_signals() == ({}, {})
    # rows: (a.u, b.v), columns: (a.y, b.z); all zero removes a.y -> b.v
    sys.set_connect_map(np.zeros((2, 2)))
    fresh = make_series([], ["a.u"], ["b.z"])
    expected = ({(1, 0): "b.v"}, {(0, 0): "a.y"})
    assert sys.unused_signals() == expected
    assert fresh.unused_signals() == expected


def test_second_call_after_set_input_map():
    sys = make_series([["b.v", "a.y"]], ["a.u"], ["b.z"])
    assert sys.unused_signals() == ({}, {})
    # rows: (a.u, b.v), one system input; all zero leaves a.u undriven
    sys.set_input_map(np.zeros((2, 1)))
    expected = ({(0, 0): "a.u"}, {})
    assert sys.unused_signals() == expected


def test_second_call_after_set_output_map():
    sys = make_series([["b.v", "a.y"]], ["a.u"], ["b.z"])
    assert sys.unused_signals() == ({}, {})
    # columns: (a.y, b.z, a.u, b.v); all zero means b.z goes nowhere
    sys.set_output_map(np.zeros((1, 4)))
    expected = ({}, {(1, 0): "b.z"})
    assert sys.unused_signals() == expected

# NOT SETTLED: a subsystem input that nothing drives but that is listed in outlist: should unused_signals report it as an unused input, or does appearing in a system output count as use?
