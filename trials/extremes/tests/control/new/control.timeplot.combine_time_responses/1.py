import numpy as np
import pytest
from control.timeplot import combine_time_responses
from control.timeresp import TimeResponseData


def _data(offset, scale=1.0):
    """Return 2-output, 2-state, 2-input, 3-sample single-trace arrays."""
    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    y = (base + offset) * scale
    x = (base + offset + 10.0) * scale
    u = (base + offset + 20.0) * scale
    return y, x, u


def _single(offset, scale=1.0, tscale=1.0):
    t = np.array([0.0, 1.0, 2.0]) * tscale
    y, x, u = _data(offset, scale)
    return TimeResponseData(t, y, x, u)


def _multi(offsets, labels):
    t = np.array([0.0, 1.0, 2.0])
    arrays = [_data(o) for o in offsets]
    # Shape is (signal, trace, time)
    y, x, u = (np.stack([a[i] for a in arrays], axis=1) for i in range(3))
    return TimeResponseData(t, y, x, u, trace_labels=labels)


def _close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_returns_time_response_data():
    result = combine_time_responses([_single(0), _single(100)])
    assert isinstance(result, TimeResponseData)


def test_two_single_traces_are_stacked_in_order():
    result = combine_time_responses([_single(0), _single(100)])
    assert result.ntraces == 2  # 1 + 1
    assert result.noutputs == 2
    assert result.nstates == 2
    assert result.ninputs == 2
    _close(result.time, [0.0, 1.0, 2.0])
    assert result.y.shape == (2, 2, 3)  # (outputs, traces, samples)
    assert result.x.shape == (2, 2, 3)
    assert result.u.shape == (2, 2, 3)
    # trace 0 = base + 0; trace 1 = base + 100
    _close(result.y[:, 0, :], [[1, 2, 3], [4, 5, 6]])
    _close(result.y[:, 1, :], [[101, 102, 103], [104, 105, 106]])
    # states = base + offset + 10
    _close(result.x[:, 0, :], [[11, 12, 13], [14, 15, 16]])
    _close(result.x[:, 1, :], [[111, 112, 113], [114, 115, 116]])
    # inputs = base + offset + 20
    _close(result.u[:, 0, :], [[21, 22, 23], [24, 25, 26]])
    _close(result.u[:, 1, :], [[121, 122, 123], [124, 125, 126]])


def test_multi_trace_and_single_trace_are_combined():
    result = combine_time_responses(
        [_multi([0, 100], ["a", "b"]), _single(200)],
        trace_labels=["p", "q", "r"])
    assert result.ntraces == 3  # 2 + 1
    assert result.y.shape == (2, 3, 3)
    # first samples of output 0: 1+0, 1+100, 1+200
    _close(result.y[0, :, 0], [1, 101, 201])
    # first samples of state 0: 11+0, 11+100, 11+200
    _close(result.x[0, :, 0], [11, 111, 211])
    # first samples of input 0: 21+0, 21+100, 21+200
    _close(result.u[0, :, 0], [21, 121, 221])
    assert list(result.trace_labels) == ["p", "q", "r"]


def test_explicit_trace_labels_are_used():
    result = combine_time_responses(
        [_single(0), _single(100)], trace_labels=["first", "second"])
    assert list(result.trace_labels) == ["first", "second"]


def test_trace_labels_taken_from_input_data():
    result = combine_time_responses(
        [_multi([0, 100], ["a", "b"]), _multi([200, 300], ["c", "d"])])
    assert result.ntraces == 4  # 2 + 2
    assert list(result.trace_labels) == ["a", "b", "c", "d"]
    # 1+0, 1+100, 1+200, 1+300
    _close(result.y[0, :, 0], [1, 101, 201, 301])


def test_title_is_set():
    result = combine_time_responses(
        [_single(0), _single(100)], title="My combined title")
    assert result.title == "My combined title"


@pytest.mark.parametrize("scale, tscale", [(1e-12, 1e-12), (1e12, 1e12)])
def test_extreme_magnitudes_are_preserved(scale, tscale):
    result = combine_time_responses(
        [_single(0, scale, tscale), _single(100, scale, tscale)])
    # time = [0, 1, 2] * tscale
    _close(result.time, [0.0, 1.0 * tscale, 2.0 * tscale])
    # output 0: [1, 2, 3]*scale and [101, 102, 103]*scale
    _close(result.y[0], np.array([[1, 2, 3], [101, 102, 103]]) * scale)
    # state 0: [11, 12, 13]*scale and [111, 112, 113]*scale
    _close(result.x[0], np.array([[11, 12, 13], [111, 112, 113]]) * scale)
    # input 0: [21, 22, 23]*scale and [121, 122, 123]*scale
    _close(result.u[0], np.array([[21, 22, 23], [121, 122, 123]]) * scale)


def test_second_call_with_changed_response_and_settings():
    shared = _single(0)
    first = combine_time_responses(
        [shared, _single(100)], trace_labels=["a", "b"], title="one")
    second = combine_time_responses(
        [shared, _single(200)], trace_labels=["c", "d"], title="two")
    # second output 0 at t=0: 1+0, 1+200
    _close(second.y[0, :, 0], [1, 201])
    assert list(second.trace_labels) == ["c", "d"]
    assert second.title == "two"
    # first result is unchanged: 1+0, 1+100
    _close(first.y[0, :, 0], [1, 101])
    assert list(first.trace_labels) == ["a", "b"]
    assert first.title == "one"


# NOT SETTLED: trace labels for unlabeled inputs when trace_labels is omitted: should they be None, or derived from each response's title or system name?
# NOT SETTLED: the default title is only described as "plot type and system name(s)": what exact string and format should it have?
