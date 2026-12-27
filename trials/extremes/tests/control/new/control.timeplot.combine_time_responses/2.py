import numpy as np
import pytest

from control.timeplot import combine_time_responses
from control.timeresp import TimeResponseData

TIME = np.array([0.0, 1.0, 2.0, 3.0])


def make_response(offset, scale=1.0, time=TIME):
    """Single-trace response with 2 outputs, 3 states and 2 inputs."""
    base = np.arange(1.0, 5.0)  # [1, 2, 3, 4]
    outputs = scale * np.array([base + offset, 2 * base + offset])
    states = scale * np.array(
        [3 * base + offset, 4 * base + offset, 5 * base + offset])
    inputs = scale * np.array([6 * base + offset, 7 * base + offset])
    return TimeResponseData(
        time, outputs, states, inputs, issiso=False,
        output_labels=["y0", "y1"], state_labels=["x0", "x1", "x2"],
        input_labels=["u0", "u1"])


def make_multi(offsets, labels):
    """Multi-trace response built directly, shape (signals, traces, time)."""
    singles = [make_response(k) for k in offsets]
    return TimeResponseData(
        TIME,
        np.stack([r.outputs for r in singles], axis=1),
        np.stack([r.states for r in singles], axis=1),
        np.stack([r.inputs for r in singles], axis=1),
        issiso=False, multi_trace=True, trace_labels=labels,
        output_labels=["y0", "y1"], state_labels=["x0", "x1", "x2"],
        input_labels=["u0", "u1"])


def check_trace(result, index, offset, scale=1.0):
    b = np.arange(1.0, 5.0)  # [1, 2, 3, 4]
    # outputs: scale * (m*b + offset), m = 1, 2
    y = scale * np.array([b + offset, 2 * b + offset])
    # states: scale * (m*b + offset), m = 3, 4, 5
    x = scale * np.array([3 * b + offset, 4 * b + offset, 5 * b + offset])
    # inputs: scale * (m*b + offset), m = 6, 7
    u = scale * np.array([6 * b + offset, 7 * b + offset])
    np.testing.assert_allclose(result.outputs[:, index, :], y, rtol=1e-6)
    np.testing.assert_allclose(result.states[:, index, :], x, rtol=1e-6)
    np.testing.assert_allclose(result.inputs[:, index, :], u, rtol=1e-6)


def test_returns_time_response_data():
    result = combine_time_responses([make_response(0), make_response(10)])
    assert isinstance(result, TimeResponseData)


def test_shapes_of_combined_data():
    result = combine_time_responses(
        [make_response(0), make_response(10), make_response(20)])
    assert result.ntraces == 3  # three single-trace responses
    assert result.outputs.shape == (2, 3, 4)  # (outputs, traces, times)
    assert result.states.shape == (3, 3, 4)  # (states, traces, times)
    assert result.inputs.shape == (2, 3, 4)  # (inputs, traces, times)


def test_values_keep_list_order():
    result = combine_time_responses(
        [make_response(20), make_response(0), make_response(10)])
    check_trace(result, 0, 20)
    check_trace(result, 1, 0)
    check_trace(result, 2, 10)


def test_time_and_signal_labels_preserved():
    result = combine_time_responses([make_response(0), make_response(10)])
    np.testing.assert_allclose(result.time, [0, 1, 2, 3], rtol=1e-6)
    assert list(result.output_labels) == ["y0", "y1"]
    assert list(result.state_labels) == ["x0", "x1", "x2"]
    assert list(result.input_labels) == ["u0", "u1"]


def test_explicit_trace_labels():
    result = combine_time_responses(
        [make_response(0), make_response(10)], trace_labels=["a", "b"])
    assert list(result.trace_labels) == ["a", "b"]


def test_explicit_title():
    result = combine_time_responses(
        [make_response(0), make_response(10)], title="My title")
    assert result.title == "My title"


def test_combine_multi_trace_inputs_takes_their_labels():
    result = combine_time_responses(
        [make_multi([0, 10], ["a", "b"]), make_multi([20, 30], ["c", "d"])])
    assert result.ntraces == 4  # 2 + 2
    assert list(result.trace_labels) == ["a", "b", "c", "d"]
    for index, offset in enumerate([0, 10, 20, 30]):
        check_trace(result, index, offset)


def test_combine_multi_and_single_trace():
    result = combine_time_responses(
        [make_multi([0, 10], ["a", "b"]), make_response(20)])
    assert result.ntraces == 3  # 2 + 1
    for index, offset in enumerate([0, 10, 20]):
        check_trace(result, index, offset)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_values(scale):
    result = combine_time_responses(
        [make_response(0, scale), make_response(10, scale)])
    check_trace(result, 0, 0, scale)
    check_trace(result, 1, 10, scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_very_small_and_very_large_time(scale):
    time = TIME * scale
    result = combine_time_responses(
        [make_response(0, time=time), make_response(10, time=time)])
    # scale * [0, 1, 2, 3]
    np.testing.assert_allclose(
        result.time, [0, scale, 2 * scale, 3 * scale], rtol=1e-6)


def test_second_call_with_changed_labels_and_title():
    responses = [make_response(0), make_response(10)]
    combine_time_responses(responses, trace_labels=["a", "b"], title="one")
    result = combine_time_responses(
        responses, trace_labels=["c", "d"], title="two")
    assert list(result.trace_labels) == ["c", "d"]
    assert result.title == "two"
    check_trace(result, 0, 0)
    check_trace(result, 1, 10)


def test_second_call_with_changed_response_list():
    first = make_response(0)
    combine_time_responses([first, make_response(10)])
    result = combine_time_responses([first, make_response(20)])
    assert result.ntraces == 2
    check_trace(result, 0, 0)
    check_trace(result, 1, 20)

# NOT SETTLED: trace labels for inputs without any, when trace_labels is omitted: should they be None, or derived from each response's title or system name?
