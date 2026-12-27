import numpy as np
import pytest

from control.nlsys import InterconnectedSystem, NonlinearIOSystem


def make_sys(name, inputs, outputs):
    """Static system with the given signal names."""
    noutputs = len(outputs)

    def outfcn(t, x, u, params):
        return np.zeros(noutputs)

    return NonlinearIOSystem(
        None, outfcn, inputs=inputs, outputs=outputs, states=0, name=name)


def make_pair():
    # a is system 0 and b is system 1; signal indices follow list order
    return [
        make_sys("a", ["r", "d"], ["y", "z"]),
        make_sys("b", ["e", "f"], ["v", "w"]),
    ]


def test_all_signals_used_gives_empty_dicts():
    sys = InterconnectedSystem(
        [make_sys("a", ["r"], ["y"]), make_sys("b", ["e"], ["v"])],
        connections=[[(1, 0), (0, 0)]],     # a.y -> b.e
        inplist=[(0, 0)],                   # a.r
        outlist=[(1, 0)])                   # b.v
    unused_inputs, unused_outputs = sys.unused_signals()
    # inputs: {a.r, b.e} - {a.r, b.e} = {}
    assert unused_inputs == {}
    # outputs: {a.y, b.v} - {a.y, b.v} = {}
    assert unused_outputs == {}


def test_partial_wiring_reports_indices_and_names():
    sys = InterconnectedSystem(
        make_pair(),
        connections=[[(1, 0), (0, 0)]],     # a.y -> b.e
        inplist=[(0, 0)],                   # a.r
        outlist=[(1, 0)])                   # b.v
    unused_inputs, unused_outputs = sys.unused_signals()
    # all inputs {a.r, a.d, b.e, b.f} - used {a.r, b.e} = {a.d, b.f}
    assert unused_inputs == {(0, 1): "a.d", (1, 1): "b.f"}
    # all outputs {a.y, a.z, b.v, b.w} - used {a.y, b.v} = {a.z, b.w}
    assert unused_outputs == {(0, 1): "a.z", (1, 1): "b.w"}


def test_nothing_wired_reports_every_signal():
    sys = InterconnectedSystem(
        make_pair(), connections=[], inplist=[], outlist=[])
    unused_inputs, unused_outputs = sys.unused_signals()
    # 2 systems * 2 inputs = 4 unused inputs
    assert unused_inputs == {
        (0, 0): "a.r", (0, 1): "a.d", (1, 0): "b.e", (1, 1): "b.f"}
    # 2 systems * 2 outputs = 4 unused outputs
    assert unused_outputs == {
        (0, 0): "a.y", (0, 1): "a.z", (1, 0): "b.v", (1, 1): "b.w"}


def test_external_inputs_and_outputs_only():
    sys = InterconnectedSystem(
        make_pair(), connections=[],
        inplist=[(0, 1), (1, 0)],           # a.d, b.e
        outlist=[(0, 0), (1, 1)])           # a.y, b.w
    unused_inputs, unused_outputs = sys.unused_signals()
    # {a.r, a.d, b.e, b.f} - {a.d, b.e} = {a.r, b.f}
    assert unused_inputs == {(0, 0): "a.r", (1, 1): "b.f"}
    # {a.y, a.z, b.v, b.w} - {a.y, b.w} = {a.z, b.v}
    assert unused_outputs == {(0, 1): "a.z", (1, 0): "b.v"}


def test_fan_out_and_summed_connections():
    sys = InterconnectedSystem(
        make_pair(),
        connections=[
            [(1, 0), (0, 0)],               # a.y -> b.e
            [(1, 1), (0, 0)],               # a.y -> b.f (fan out)
            [(0, 0), (1, 0), (1, 1)],       # b.v + b.w -> a.r
        ],
        inplist=[], outlist=[])
    unused_inputs, unused_outputs = sys.unused_signals()
    # {a.r, a.d, b.e, b.f} - {a.r, b.e, b.f} = {a.d}
    assert unused_inputs == {(0, 1): "a.d"}
    # {a.y, a.z, b.v, b.w} - {a.y, b.v, b.w} = {a.z}
    assert unused_outputs == {(0, 1): "a.z"}


def test_negative_gain_counts_as_used():
    sys = InterconnectedSystem(
        make_pair(),
        connections=[[(1, 0), (0, 0, -1)]],     # -a.y -> b.e
        inplist=[(0, 0)],
        outlist=[(1, 0, -1)])                   # -b.v
    unused_inputs, unused_outputs = sys.unused_signals()
    # {a.r, a.d, b.e, b.f} - {a.r, b.e} = {a.d, b.f}
    assert unused_inputs == {(0, 1): "a.d", (1, 1): "b.f"}
    # {a.y, a.z, b.v, b.w} - {a.y, b.v} = {a.z, b.w}
    assert unused_outputs == {(0, 1): "a.z", (1, 1): "b.w"}


def test_self_loop_counts_as_used():
    sys = InterconnectedSystem(
        [make_sys("a", ["r", "d"], ["y", "z"])],
        connections=[[(0, 1), (0, 1)]],     # a.z -> a.d
        inplist=[], outlist=[])
    unused_inputs, unused_outputs = sys.unused_signals()
    # {a.r, a.d} - {a.d} = {a.r}
    assert unused_inputs == {(0, 0): "a.r"}
    # {a.y, a.z} - {a.z} = {a.y}
    assert unused_outputs == {(0, 0): "a.y"}


def test_unequal_signal_counts_index_correctly():
    sys = InterconnectedSystem(
        [
            make_sys("p", ["i0"], ["o0", "o1", "o2"]),
            make_sys("q", ["j0", "j1", "j2"], ["k0"]),
        ],
        connections=[[(1, 1), (0, 2)]],     # p.o2 -> q.j1
        inplist=[(1, 2)],                   # q.j2
        outlist=[(0, 1)])                   # p.o1
    unused_inputs, unused_outputs = sys.unused_signals()
    # {p.i0, q.j0, q.j1, q.j2} - {q.j1, q.j2} = {p.i0, q.j0}
    assert unused_inputs == {(0, 0): "p.i0", (1, 0): "q.j0"}
    # {p.o0, p.o1, p.o2, q.k0} - {p.o2, p.o1} = {p.o0, q.k0}
    assert unused_outputs == {(0, 0): "p.o0", (1, 0): "q.k0"}


def test_reflects_maps_replaced_after_construction():
    sys = InterconnectedSystem(
        [make_sys("a", ["r"], ["y"]), make_sys("b", ["e"], ["v"])],
        connections=[], inplist=[(0, 0)], outlist=[(1, 0)])
    # before: {a.r, b.e} - {a.r} = {b.e}; {a.y, b.v} - {b.v} = {a.y}
    assert sys.unused_signals() == ({(1, 0): "b.e"}, {(0, 0): "a.y"})
    # rows are subsystem inputs, columns subsystem outputs: a.y -> b.e
    sys.set_connect_map(np.array([[0, 0], [1, 0]]))
    # after: {b.e} - {b.e} = {}; {a.y} - {a.y} = {}
    assert sys.unused_signals() == ({}, {})

# NOT SETTLED: a subsystem input that nothing drives but that is listed in outlist, does it count as used or unused?
