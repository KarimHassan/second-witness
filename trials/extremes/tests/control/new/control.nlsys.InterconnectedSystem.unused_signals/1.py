import numpy as np
import pytest

from control.nlsys import InterconnectedSystem, NonlinearIOSystem


def make_sub(name, inputs, outputs):
    n = len(outputs)

    def outfcn(t, x, u, params):
        return np.zeros(n)

    return NonlinearIOSystem(
        None, outfcn, inputs=inputs, outputs=outputs, name=name)


def make_pair():
    return [make_sub("a", ["u1", "u2"], ["y1", "y2"]),
            make_sub("b", ["v1", "v2"], ["z1", "z2"])]


def make_system(connections, inplist, outlist):
    return InterconnectedSystem(
        make_pair(), connections=connections, inplist=inplist,
        outlist=outlist, inputs=len(inplist), outputs=len(outlist))


def make_base():
    # b.v1 <- a.y1; system input -> a.u1; system output <- b.z1
    return make_system([[(1, 0), (0, 0)]], [(0, 0)], [(1, 0)])


def check(system, expected_inputs, expected_outputs):
    unused_inputs, unused_outputs = system.unused_signals()
    assert unused_inputs == expected_inputs
    assert unused_outputs == expected_outputs


# inputs {a.u1, a.u2, b.v1, b.v2} - used {a.u1, b.v1} = {a.u2, b.v2}
BASE_INPUTS = {(0, 1): "a.u2", (1, 1): "b.v2"}
# outputs {a.y1, a.y2, b.z1, b.z2} - used {a.y1, b.z1} = {a.y2, b.z2}
BASE_OUTPUTS = {(0, 1): "a.y2", (1, 1): "b.z2"}


def test_partially_connected_system():
    check(make_base(), BASE_INPUTS, BASE_OUTPUTS)


def test_nothing_connected():
    system = make_system([], [], [])
    # 2 systems * 2 inputs = 4 unused; 2 systems * 2 outputs = 4 unused
    check(system,
          {(0, 0): "a.u1", (0, 1): "a.u2", (1, 0): "b.v1", (1, 1): "b.v2"},
          {(0, 0): "a.y1", (0, 1): "a.y2", (1, 0): "b.z1", (1, 1): "b.z2"})


def test_everything_used():
    system = make_system(
        [[(1, 0), (0, 0)], [(1, 1), (0, 1)]],
        [(0, 0), (0, 1)],
        [(1, 0), (1, 1)])
    # inputs: 4 - 2 external - 2 internal = 0
    # outputs: 4 - 2 internal - 2 external = 0
    check(system, {}, {})


def test_output_fanned_out_is_used_once():
    system = make_system(
        [[(1, 0), (0, 0)], [(1, 1), (0, 0)]],
        [(0, 0)],
        [(1, 0)])
    # used inputs {a.u1, b.v1, b.v2}; unused = {a.u2}
    # used outputs {a.y1, b.z1}; unused = {a.y2, b.z2}
    check(system, {(0, 1): "a.u2"}, BASE_OUTPUTS)


def test_feedback_connection():
    system = make_system(
        [[(1, 0), (0, 0)], [(0, 1), (1, 1)]],
        [(0, 0)],
        [(1, 0)])
    # used inputs {a.u1, a.u2, b.v1}; unused = {b.v2}
    # used outputs {a.y1, b.z1, b.z2}; unused = {a.y2}
    check(system, {(1, 1): "b.v2"}, {(0, 1): "a.y2"})


def test_repeated_call_is_unchanged():
    system = make_base()
    check(system, BASE_INPUTS, BASE_OUTPUTS)
    check(system, BASE_INPUTS, BASE_OUTPUTS)


def test_second_call_after_set_connect_map():
    system = make_base()
    check(system, BASE_INPUTS, BASE_OUTPUTS)

    # rows: subsystem inputs, columns: subsystem outputs
    connect_map = np.zeros((4, 4))
    connect_map[3, 1] = 1  # b.v2 <- a.y2
    system.set_connect_map(connect_map)

    # used inputs {a.u1, b.v2}; unused = {a.u2, b.v1}
    # used outputs {a.y2, b.z1}; unused = {a.y1, b.z2}
    expected = ({(0, 1): "a.u2", (1, 0): "b.v1"},
                {(0, 0): "a.y1", (1, 1): "b.z2"})
    check(system, *expected)
    check(make_system([[(1, 1), (0, 1)]], [(0, 0)], [(1, 0)]), *expected)


def test_second_call_after_set_input_map():
    system = make_base()
    check(system, BASE_INPUTS, BASE_OUTPUTS)

    # rows: subsystem inputs, column: the single system input
    input_map = np.zeros((4, 1))
    input_map[1, 0] = 1  # a.u2
    system.set_input_map(input_map)

    # used inputs {a.u2, b.v1}; unused = {a.u1, b.v2}
    expected = ({(0, 0): "a.u1", (1, 1): "b.v2"}, BASE_OUTPUTS)
    check(system, *expected)
    check(make_system([[(1, 0), (0, 0)]], [(0, 1)], [(1, 0)]), *expected)


def test_second_call_after_set_output_map():
    system = make_base()
    check(system, BASE_INPUTS, BASE_OUTPUTS)

    # columns: 4 subsystem outputs followed by 4 subsystem inputs
    output_map = np.zeros((1, 8))
    output_map[0, 3] = 1  # b.z2
    system.set_output_map(output_map)

    # used outputs {a.y1, b.z2}; unused = {a.y2, b.z1}
    expected = (BASE_INPUTS, {(0, 1): "a.y2", (1, 0): "b.z1"})
    check(system, *expected)
    check(make_system([[(1, 0), (0, 0)]], [(0, 0)], [(1, 1)]), *expected)

# NOT SETTLED: inputs listed only in outlist, should a subsystem input that drives nothing but is copied to a system output, and has no source, count as unused?
