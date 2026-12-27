import numpy as np
import control as ct
from control.nlsys import InterconnectedSystem


def make_sys(name, inputs, outputs):
    """Static subsystem with the given signal names."""
    nout = len(outputs)
    return ct.nlsys(
        None, lambda t, x, u, params: np.zeros(nout),
        inputs=inputs, outputs=outputs, states=0, name=name)


def two_by_two():
    """Subsystems A (index 0) and B (index 1), each with 2 inputs, 2 outputs."""
    A = make_sys("A", ["a0", "a1"], ["p0", "p1"])
    B = make_sys("B", ["b0", "b1"], ["q0", "q1"])
    return [A, B]


def test_returns_two_empty_dicts_when_everything_is_used():
    A = make_sys("A", ["a0"], ["p0"])
    B = make_sys("B", ["b0"], ["q0"])
    sys = InterconnectedSystem(
        [A, B], connections=[["B.b0", "A.p0"]],
        inplist=["A.a0"], outlist=["B.q0"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # inputs: a0 from inplist, b0 from connection -> none unused
    assert unused_inputs == {}
    # outputs: p0 in connection, q0 in outlist -> none unused
    assert unused_outputs == {}


def test_reports_unused_inputs_and_outputs_with_indices_and_names():
    sys = InterconnectedSystem(
        two_by_two(), connections=[["B.b0", "A.p0"]],
        inplist=["A.a0"], outlist=["B.q0"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # inputs used: a0 (inplist), b0 (connection); left: a1=(0,1), b1=(1,1)
    assert unused_inputs == {(0, 1): "A.a1", (1, 1): "B.b1"}
    # outputs used: p0 (connection), q0 (outlist); left: p1=(0,1), q1=(1,1)
    assert unused_outputs == {(0, 1): "A.p1", (1, 1): "B.q1"}


def test_subsystem_with_nothing_attached_is_fully_unused():
    sys = InterconnectedSystem(
        two_by_two(), connections=[],
        inplist=["A.a0", "A.a1"], outlist=["A.p0", "A.p1"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # all of A is used; both inputs and both outputs of B (index 1) are not
    assert unused_inputs == {(1, 0): "B.b0", (1, 1): "B.b1"}
    assert unused_outputs == {(1, 0): "B.q0", (1, 1): "B.q1"}


def test_negative_gain_connection_counts_as_used():
    A = make_sys("A", ["a0", "a1"], ["p0"])
    B = make_sys("B", ["b0"], ["q0"])
    sys = InterconnectedSystem(
        [A, B], connections=[["B.b0", "A.p0"], ["A.a1", "-B.q0"]],
        inplist=["A.a0"], outlist=["A.p0"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # a0 external, a1 = -q0, b0 = p0; p0 and q0 both feed connections
    assert unused_inputs == {}
    assert unused_outputs == {}


def test_one_output_feeding_two_inputs():
    A = make_sys("A", ["a0"], ["p0", "p1"])
    B = make_sys("B", ["b0", "b1"], ["q0"])
    sys = InterconnectedSystem(
        [A, B], connections=[["B.b0", "A.p1"], ["B.b1", "A.p1"]],
        inplist=["A.a0"], outlist=["B.q0"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # a0 external, b0 and b1 driven by p1
    assert unused_inputs == {}
    # p1 (connections) and q0 (outlist) used; p0=(0,0) is not
    assert unused_outputs == {(0, 0): "A.p0"}


def test_one_system_input_shared_by_two_subsystems():
    sys = InterconnectedSystem(
        two_by_two(), connections=[],
        inplist=[["A.a1", "B.b1"]], outlist=["A.p1", "B.q1"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # a1 and b1 are fed by the shared input; a0 and b0 are not fed
    assert unused_inputs == {(0, 0): "A.a0", (1, 0): "B.b0"}
    # p1 and q1 are in outlist; p0 and q0 are not used
    assert unused_outputs == {(0, 0): "A.p0", (1, 0): "B.q0"}


def test_indices_with_subsystems_of_different_sizes():
    A = make_sys("A", ["a0"], ["p0", "p1", "p2"])
    B = make_sys("B", ["b0", "b1", "b2"], ["q0"])
    C = make_sys("C", ["c0", "c1"], ["r0", "r1"])
    sys = InterconnectedSystem(
        [A, B, C], connections=[["C.c1", "A.p2"]],
        inplist=["A.a0", "B.b2"], outlist=["C.r1"])
    unused_inputs, unused_outputs = sys.unused_signals()
    # used inputs: a0, b2, c1; left: b0, b1, c0
    assert unused_inputs == {(1, 0): "B.b0", (1, 1): "B.b1", (2, 0): "C.c0"}
    # used outputs: p2, r1; left: p0, p1, q0, r0
    assert unused_outputs == {
        (0, 0): "A.p0", (0, 1): "A.p1", (1, 0): "B.q0", (2, 0): "C.r0"}


def test_result_reflects_replaced_connect_map():
    A = make_sys("A", ["a0"], ["p0"])
    B = make_sys("B", ["b0"], ["q0"])
    sys = InterconnectedSystem(
        [A, B], connections=[["B.b0", "A.p0"]],
        inplist=["A.a0"], outlist=["B.q0"])
    # 2 subsystem inputs by 2 subsystem outputs, all zero: no connections
    sys.set_connect_map(np.zeros((2, 2)))
    unused_inputs, unused_outputs = sys.unused_signals()
    # b0 no longer driven; p0 no longer goes anywhere
    assert unused_inputs == {(1, 0): "B.b0"}
    assert unused_outputs == {(0, 0): "A.p0"}

# NOT SETTLED: A subsystem input that is listed in outlist but driven by neither a connection nor inplist could be called unused or used. Should unused_signals report it?
