import numpy as np
import pytest
import mne
from scipy import sparse

from mne.stats.regression import linear_regression_raw

SFREQ = 100.0
SCALES = np.array([1.0, -2.0])  # per-channel multipliers of each response


def kernel(lags, peak, amp):
    """Triangle of half-width 10 samples, equal to amp at lag == peak."""
    lags = np.asarray(lags, float)
    return amp * np.clip(1.0 - np.abs(lags - peak) / 10.0, 0.0, None)


def resp_a(lags):
    return kernel(lags, peak=10, amp=2e-6)  # nonzero only for lags 1..19


def resp_b(lags):
    return kernel(lags, peak=20, amp=-3e-6)  # nonzero only for lags 11..29


def make_events(codes=(1, 2), n_events=200, start=150, tail=150, even=False,
                seed=0):
    rng = np.random.RandomState(seed)
    gaps = rng.randint(20, 46, n_events - 1)
    if even:
        gaps = gaps + gaps % 2
    samples = start + np.concatenate([[0], np.cumsum(gaps)])
    ids = rng.choice(codes, n_events)
    events = np.column_stack([samples, np.zeros(n_events, int), ids])
    return events.astype(int), int(samples[-1] + tail)


def add_response(signal, samples, resp, weights=None):
    """Add resp(lag) * weight at every event (overlaps sum linearly)."""
    if weights is None:
        weights = np.ones(len(samples))
    lags = np.arange(0, 31)
    for sample, weight in zip(samples, weights):
        signal[sample + lags] += weight * resp(lags)


def make_raw(signal, ch_types=("eeg", "eeg"), names=("E1", "E2")):
    info = mne.create_info(list(names), SFREQ, list(ch_types))
    data = np.outer(SCALES, signal)
    return mne.io.RawArray(data, info, verbose=False)


def two_condition_data(**kwargs):
    events, n_times = make_events(**kwargs)
    signal = np.zeros(n_times)
    add_response(signal, events[events[:, 2] == 1, 0], resp_a)
    add_response(signal, events[events[:, 2] == 2, 0], resp_b)
    return signal, events


def check_response(evoked, resp, sfreq=SFREQ, step=1):
    # lag in original samples = time * sfreq_of_output * decim step
    lags = np.round(evoked.times * sfreq).astype(int) * step
    # channel 0 = 1 * resp(lag), channel 1 = -2 * resp(lag)
    expected = np.outer(SCALES, resp(lags))
    np.testing.assert_allclose(evoked.data, expected, rtol=0, atol=1e-11)


def check_window(evoked, tmin, tmax, sfreq=SFREQ):
    assert evoked.times[0] == pytest.approx(tmin)
    assert abs(evoked.times[-1] - tmax) <= 1.0 / sfreq + 1e-9
    np.testing.assert_allclose(np.diff(evoked.times), 1.0 / sfreq)


def test_returns_dict_of_evokeds_keyed_by_condition():
    signal, events = two_condition_data()
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5)
    assert isinstance(out, dict)
    assert set(out) == {"a", "b"}
    for evoked in out.values():
        assert isinstance(evoked, mne.Evoked)
        assert evoked.ch_names == ["E1", "E2"]
        assert evoked.info["sfreq"] == SFREQ
        check_window(evoked, -0.1, 0.5)


def test_overlapping_responses_are_recovered():
    signal, events = two_condition_data()
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5)
    # a: peak 2e-6 at 10/100 = 0.1 s; b: peak -3e-6 at 20/100 = 0.2 s
    check_response(out["a"], resp_a)
    check_response(out["b"], resp_b)


def test_default_time_window():
    signal, events = two_condition_data()
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2))
    for key, resp in (("a", resp_a), ("b", resp_b)):
        check_window(out[key], -0.1, 1.0)
        check_response(out[key], resp)


def test_dict_windows_with_default_for_missing_keys():
    signal, events = two_condition_data()
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2),
                                tmin=dict(a=-0.2), tmax=dict(a=0.4))
    check_window(out["a"], -0.2, 0.4)
    check_window(out["b"], -0.1, 1.0)  # documented defaults
    check_response(out["a"], resp_a)
    check_response(out["b"], resp_b)


def test_event_id_none_uses_all_events():
    signal, events = two_condition_data()
    out = linear_regression_raw(make_raw(signal), events, tmin=-0.1, tmax=0.5)
    assert len(out) == 2
    # key names are not documented; identify by the sign of channel 0
    evokeds = sorted(out.values(), key=lambda e: e.data[0].sum())
    check_response(evokeds[0], resp_b)  # negative response
    check_response(evokeds[1], resp_a)  # positive response


def test_event_id_iterable_pools_codes():
    events, n_times = make_events(codes=(1, 2))
    signal = np.zeros(n_times)
    add_response(signal, events[:, 0], resp_a)  # same response for both codes
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(pooled=[1, 2]),
                                tmin=-0.1, tmax=0.5)
    assert set(out) == {"pooled"}
    check_response(out["pooled"], resp_a)


def test_codes_absent_from_event_id_are_not_modeled():
    events, n_times = make_events(codes=(1, 9))
    signal = np.zeros(n_times)
    add_response(signal, events[events[:, 2] == 1, 0], resp_a)
    out = linear_regression_raw(make_raw(signal), events, event_id=dict(a=1),
                                tmin=-0.1, tmax=0.5)
    assert set(out) == {"a"}
    check_response(out["a"], resp_a)


def test_continuous_covariate():
    events, n_times = make_events(codes=(1,))
    values = np.random.RandomState(1).uniform(-2.0, 3.0, len(events))
    signal = np.zeros(n_times)
    add_response(signal, events[:, 0], resp_a)
    add_response(signal, events[:, 0], resp_b, weights=values)
    out = linear_regression_raw(make_raw(signal), events, event_id=dict(a=1),
                                covariates=dict(intensity=values),
                                tmin=-0.1, tmax=0.5)
    assert set(out) == {"a", "intensity"}
    check_response(out["a"], resp_a)  # response at intensity 0
    check_response(out["intensity"], resp_b)  # change per unit intensity


def test_covariate_specific_window():
    events, n_times = make_events(codes=(1,))
    values = np.random.RandomState(2).uniform(0.5, 2.0, len(events))
    signal = np.zeros(n_times)
    add_response(signal, events[:, 0], resp_a)
    add_response(signal, events[:, 0], resp_b, weights=values)
    out = linear_regression_raw(make_raw(signal), events, event_id=dict(a=1),
                                covariates=dict(x=values),
                                tmin=dict(x=-0.2), tmax=dict(x=0.6))
    check_window(out["a"], -0.1, 1.0)
    check_window(out["x"], -0.2, 0.6)
    check_response(out["a"], resp_a)
    check_response(out["x"], resp_b)


def test_decim_subsamples_data():
    signal, events = two_condition_data(even=True)
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5,
                                decim=2)
    for key, resp in (("a", resp_a), ("b", resp_b)):
        assert out[key].info["sfreq"] == pytest.approx(50.0)  # 100 / 2
        check_window(out[key], -0.1, 0.5, sfreq=50.0)
        check_response(out[key], resp, sfreq=50.0, step=2)


def test_reject_removes_artifact_segment():
    signal, events = two_condition_data()
    signal[len(signal) // 2] += 1.0  # 1 V spike, far above 1e-3 V threshold
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5,
                                reject=dict(eeg=1e-3), tstep=1.0)
    check_response(out["a"], resp_a)
    check_response(out["b"], resp_b)


def test_flat_removes_flat_segments():
    signal, events = two_condition_data()
    signal[1000:1300] = 0.0  # three whole 1 s windows of dropout
    out = linear_regression_raw(make_raw(signal), events,
                                event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5,
                                flat=dict(eeg=1e-9), tstep=1.0)
    check_response(out["a"], resp_a)
    check_response(out["b"], resp_b)


def test_default_picks_good_data_channels():
    signal, events = two_condition_data()
    info = mne.create_info(["E1", "E2", "E3", "EOG"], SFREQ,
                           ["eeg", "eeg", "eeg", "eog"])
    data = np.outer([1.0, -2.0, 1.0, 1.0], signal)
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.info["bads"] = ["E3"]
    out = linear_regression_raw(raw, events, event_id=dict(a=1, b=2),
                                tmin=-0.1, tmax=0.5)
    assert out["a"].ch_names == ["E1", "E2"]
    check_response(out["a"], resp_a)


def test_explicit_picks_include_bad_channel():
    signal, events = two_condition_data()
    raw = make_raw(signal)
    raw.info["bads"] = ["E2"]
    out = linear_regression_raw(raw, events, event_id=dict(a=1, b=2),
                                tmin=-0.1, tmax=0.5, picks=["E2"])
    assert out["a"].ch_names == ["E2"]
    lags = np.round(out["a"].times * SFREQ).astype(int)
    # E2 = -2 * resp_a; at lag 10: -2 * 2e-6 = -4e-6
    np.testing.assert_allclose(out["a"].data[0], -2.0 * resp_a(lags),
                               rtol=0, atol=1e-11)


def test_callable_solver_receives_sparse_design():
    # events closer than the window, from sample 10 to 50 before the end,
    # so every time point is covered by the model
    signal, events = two_condition_data(start=10, tail=51)
    seen = {}

    class Stop(Exception):
        pass

    def solver(X, y):
        seen["sparse"] = sparse.issparse(X)
        seen["X"] = X.shape
        seen["y"] = y.shape
        raise Stop

    with pytest.raises(Stop):
        linear_regression_raw(make_raw(signal), events,
                              event_id=dict(a=1, b=2), tmin=-0.1, tmax=0.5,
                              solver=solver)
    assert seen["sparse"]
    assert seen["X"][0] == len(signal)
    # 2 predictors * (0.6 s * 100 Hz = 60 samples, or 61 with both ends)
    assert seen["X"][1] in (2 * 60, 2 * 61)
    # y orientation is documented inconsistently, so only compare the sizes
    assert sorted(seen["y"]) == sorted((2, len(signal)))


# LOOKS WRONG: y has shape (n_channels, n_times), I would expect (n_times, n_channels), because X has n_times rows and the stated solve of dot(X.T, y) needs matching rows.
# LOOKS WRONG: the model is Y = bX with X of shape (n_times, n_predictors * window), I would expect Y = Xb (or Y = b X.T), because the stated dimensions do not conform and the normal equations given are those of Y = Xb.
# LOOKS WRONG: the reject example uses eeg=40e-5 V and eog=250e-5 V, I would expect about 40e-5 / 10 = 40e-6 V or a few hundred microvolts for EEG and 250e-6 V for EOG, because 2.5 mV would hardly reject any ocular artifact.
# NOT SETTLED: the orientation of b returned by a callable solver; should it be (n_channels, n_predictors * window) as Y = bX suggests, or its transpose as the stated solve returns?
# NOT SETTLED: whether the sample at tmax is part of the estimated window; is tmax inclusive, as in Epochs?
