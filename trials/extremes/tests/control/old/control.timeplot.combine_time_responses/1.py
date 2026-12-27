import numpy as np
import pytest

from control.timeplot import combine_time_responses
from control.timeresp import TimeResponseData

T = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def make_mimo(offset):
    # 2 outputs, 2 states, 1 input, single trace; each signal has shape (n, 5)
    y = np.array([T + offset, 2 * T + offset])
    x = np.array([3 * T + offset, 4 * T + offset])
    u = np.array([5 * T + offset])
    return TimeResponseData(
        T, y, x, u, issiso=False,
        output_labels=["y0", "y1"],
        state_labels=["x0", "x1"],
        input_labels=["u0"],
    )


def make_siso(offset):
    return TimeResponseData(
        T, T + offset, None, 2 * T + offset, issiso=True,
        output_labels=["y0"], input_labels=["u0"],
    )


def make_multi(offsets, labels):
    # arrays are indexed (signal, trace, time)
    y = np.array([[T + k for k in offsets]])
    u = np.array([[2 * T + k for k in offsets]])
    return TimeResponseData(
        T, y, None, u, issiso=True, multi_trace=True,
        output_labels=["y0"], input_labels=["u0"], trace_labels=labels,
    )


def test_returns_time_response_data():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    assert isinstance(result, TimeResponseData)


def test_dimensions_of_combined_response():
    result = combine_time_responses(
        [make_mimo(0), make_mimo(10), make_mimo(20)])
    assert result.ntraces == 3  # 1 + 1 + 1
    assert result.noutputs == 2  # signals are not stacked
    assert result.ninputs == 1
    assert result.nstates == 2


def test_time_vector_preserved():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    np.testing.assert_allclose(result.time, T)


def test_outputs_placed_in_traces_in_list_order():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    # trace 0: [T + 0, 2T + 0]; trace 1: [T + 10, 2T + 10]
    expected = np.array([
        [T, T + 10],
        [2 * T, 2 * T + 10],
    ])
    assert result.y.shape == (2, 2, 5)  # (outputs, traces, times)
    np.testing.assert_allclose(result.y, expected)


def test_states_placed_in_traces_in_list_order():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    # trace 0: [3T + 0, 4T + 0]; trace 1: [3T + 10, 4T + 10]
    expected = np.array([
        [3 * T, 3 * T + 10],
        [4 * T, 4 * T + 10],
    ])
    assert result.x.shape == (2, 2, 5)  # (states, traces, times)
    np.testing.assert_allclose(result.x, expected)


def test_inputs_placed_in_traces_in_list_order():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    # trace 0: 5T + 0; trace 1: 5T + 10
    expected = np.array([[5 * T, 5 * T + 10]])
    assert result.u.shape == (1, 2, 5)  # (inputs, traces, times)
    np.testing.assert_allclose(result.u, expected)


def test_siso_responses_combined():
    result = combine_time_responses([make_siso(1), make_siso(2)])
    assert result.ntraces == 2  # 1 + 1
    # outputs: T + 1, T + 2
    np.testing.assert_allclose(result.y, np.array([[T + 1, T + 2]]))
    # inputs: 2T + 1, 2T + 2
    np.testing.assert_allclose(result.u, np.array([[2 * T + 1, 2 * T + 2]]))


def test_signal_labels_preserved():
    result = combine_time_responses([make_mimo(0), make_mimo(10)])
    assert list(result.output_labels) == ["y0", "y1"]
    assert list(result.state_labels) == ["x0", "x1"]
    assert list(result.input_labels) == ["u0"]


def test_explicit_trace_labels_used():
    result = combine_time_responses(
        [make_mimo(0), make_mimo(10)], trace_labels=["first", "second"])
    assert list(result.trace_labels) == ["first", "second"]


def test_multi_trace_inputs_are_concatenated():
    result = combine_time_responses(
        [make_multi([1, 2], ["a", "b"]), make_multi([3], ["c"])])
    assert result.ntraces == 3  # 2 + 1
    # outputs: T + 1, T + 2, T + 3
    np.testing.assert_allclose(result.y, np.array([[T + 1, T + 2, T + 3]]))
    # inputs: 2T + 1, 2T + 2, 2T + 3
    np.testing.assert_allclose(
        result.u, np.array([[2 * T + 1, 2 * T + 2, 2 * T + 3]]))


def test_trace_labels_taken_from_input_data():
    result = combine_time_responses(
        [make_multi([1, 2], ["a", "b"]), make_multi([3], ["c"])])
    assert list(result.trace_labels) == ["a", "b", "c"]  # ["a", "b"] + ["c"]


def test_explicit_trace_labels_override_input_labels():
    result = combine_time_responses(
        [make_multi([1, 2], ["a", "b"]), make_multi([3], ["c"])],
        trace_labels=["p", "q", "r"])  # one per trace, 2 + 1 = 3
    assert list(result.trace_labels) == ["p", "q", "r"]


def test_explicit_title_is_set():
    result = combine_time_responses(
        [make_mimo(0), make_mimo(10)], title="My combined title")
    assert result.title == "My combined title"


# NOT SETTLED: trace labels for single-trace responses that carry none, "taken from the input data or set to None", so which attribute (title, system name, other) supplies the name, and when is it None?
# NOT SETTLED: responses sampled on different time vectors, so should they be rejected, interpolated onto a common time base, or combined some other way?
