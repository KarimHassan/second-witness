import numpy as np
import pytest

import control as ct
from control.timeplot import combine_time_responses


T = np.array([0.0, 1.0, 2.0, 3.0])
OUTPUT_LABELS = ["pos", "vel"]
INPUT_LABELS = ["force"]
STATE_LABELS = ["s0", "s1", "s2"]


def make_response(offset):
    """Single-trace response: 2 outputs, 3 states, 1 input, 4 time points."""
    y = offset + np.arange(8.0).reshape(2, 4)
    x = offset + 20.0 + np.arange(12.0).reshape(3, 4)
    u = offset + 50.0 + np.arange(4.0).reshape(1, 4)
    return ct.TimeResponseData(
        T, y, x, u, output_labels=OUTPUT_LABELS,
        state_labels=STATE_LABELS, input_labels=INPUT_LABELS)


def make_multi_response(offset, labels):
    """Two-trace response with the same signals as make_response."""
    y = offset + np.arange(16.0).reshape(2, 2, 4)
    x = offset + 20.0 + np.arange(24.0).reshape(3, 2, 4)
    u = offset + 50.0 + np.arange(8.0).reshape(1, 2, 4)
    return ct.TimeResponseData(
        T, y, x, u, output_labels=OUTPUT_LABELS,
        state_labels=STATE_LABELS, input_labels=INPUT_LABELS,
        multi_trace=True, trace_labels=labels)


def test_returns_time_response_data():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert isinstance(result, ct.TimeResponseData)


def test_number_of_traces():
    result = combine_time_responses(
        [make_response(0), make_response(100), make_response(200)])
    # 1 + 1 + 1 = 3 traces
    assert result.ntraces == 3


def test_signal_dimensions_unchanged():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert result.noutputs == 2  # same outputs in each response
    assert result.nstates == 3   # same states in each response
    assert result.ninputs == 1   # same input in each response


def test_time_vector_preserved():
    result = combine_time_responses([make_response(0), make_response(100)])
    # common time vector [0, 1, 2, 3]
    np.testing.assert_allclose(result.time, [0.0, 1.0, 2.0, 3.0])


def test_outputs_placed_in_separate_traces_in_order():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert result.y.shape == (2, 2, 4)  # (outputs, traces, times)
    # trace 0: 0 + [[0..3], [4..7]]
    np.testing.assert_allclose(
        result.y[:, 0, :], [[0, 1, 2, 3], [4, 5, 6, 7]])
    # trace 1: 100 + [[0..3], [4..7]]
    np.testing.assert_allclose(
        result.y[:, 1, :], [[100, 101, 102, 103], [104, 105, 106, 107]])


def test_inputs_placed_in_separate_traces_in_order():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert result.u.shape == (1, 2, 4)  # (inputs, traces, times)
    # trace 0: 0 + 50 + [0..3]
    np.testing.assert_allclose(result.u[:, 0, :], [[50, 51, 52, 53]])
    # trace 1: 100 + 50 + [0..3]
    np.testing.assert_allclose(result.u[:, 1, :], [[150, 151, 152, 153]])


def test_states_placed_in_separate_traces_in_order():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert result.x.shape == (3, 2, 4)  # (states, traces, times)
    # trace 0: 0 + 20 + [0..11]
    np.testing.assert_allclose(
        result.x[:, 0, :],
        [[20, 21, 22, 23], [24, 25, 26, 27], [28, 29, 30, 31]])
    # trace 1: 100 + 20 + [0..11]
    np.testing.assert_allclose(
        result.x[:, 1, :],
        [[120, 121, 122, 123], [124, 125, 126, 127], [128, 129, 130, 131]])


def test_signal_labels_preserved():
    result = combine_time_responses([make_response(0), make_response(100)])
    assert list(result.output_labels) == ["pos", "vel"]
    assert list(result.input_labels) == ["force"]
    assert list(result.state_labels) == ["s0", "s1", "s2"]


def test_explicit_trace_labels():
    result = combine_time_responses(
        [make_response(0), make_response(100)],
        trace_labels=["first", "second"])
    assert list(result.trace_labels) == ["first", "second"]


def test_explicit_title():
    result = combine_time_responses(
        [make_response(0), make_response(100)], title="My comparison")
    assert result.title == "My comparison"


def test_trace_labels_taken_from_multi_trace_inputs():
    result = combine_time_responses(
        [make_multi_response(0, ["a", "b"]),
         make_multi_response(100, ["c", "d"])])
    # 2 + 2 = 4 traces, names in input order
    assert result.ntraces == 4
    assert list(result.trace_labels) == ["a", "b", "c", "d"]


def test_multi_trace_inputs_data_concatenated():
    result = combine_time_responses(
        [make_multi_response(0, ["a", "b"]),
         make_multi_response(100, ["c", "d"])])
    assert result.y.shape == (2, 4, 4)
    # second input's second trace is combined trace 3:
    # output 0 = 100 + [4..7], output 1 = 100 + [12..15]
    np.testing.assert_allclose(
        result.y[:, 3, :], [[104, 105, 106, 107], [112, 113, 114, 115]])
    # input = 100 + 50 + [4..7]
    np.testing.assert_allclose(result.u[:, 3, :], [[154, 155, 156, 157]])
    # state 0 = 100 + 20 + [4..7], state 1 = 120 + [12..15],
    # state 2 = 120 + [20..23]
    np.testing.assert_allclose(
        result.x[:, 3, :],
        [[124, 125, 126, 127], [132, 133, 134, 135], [140, 141, 142, 143]])


def test_mixed_multi_and_single_trace():
    result = combine_time_responses(
        [make_multi_response(0, ["a", "b"]), make_response(100)])
    # 2 + 1 = 3 traces
    assert result.ntraces == 3
    assert result.y.shape == (2, 3, 4)
    # multi-trace output 0, trace 1 = [4..7]
    np.testing.assert_allclose(result.y[0, 1, :], [4, 5, 6, 7])
    # single response output 0 = 100 + [0..3]
    np.testing.assert_allclose(result.y[0, 2, :], [100, 101, 102, 103])


def test_source_responses_not_modified():
    first, second = make_response(0), make_response(100)
    combine_time_responses([first, second], trace_labels=["p", "q"])
    # originals keep 0 + [0..7] and 100 + [0..7]
    np.testing.assert_allclose(first.y, np.arange(8.0).reshape(2, 4))
    np.testing.assert_allclose(second.y, 100 + np.arange(8.0).reshape(2, 4))


# NOT SETTLED: "trace names are taken from the input data or set to None" does not say which attribute names a single-trace response, so which of its title, system name or nothing should become its trace label, and is None one value or one per trace?
# NOT SETTLED: "Defaults to plot type and system name(s)" gives no format, so what exact string should the default title be, and should it be stored in the result or only generated when plotting?
