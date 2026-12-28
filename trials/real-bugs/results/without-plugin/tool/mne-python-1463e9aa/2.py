import mne
import numpy as np
import pytest
from mne.stats.regression import linear_regression_raw

SFREQ = 100.0
N_TIMES = 12000
SCALES = np.array([1.0, -2.0])  # per-channel multiplier of every true response


def bump(t, start, stop, amp):
    """Return amp * sin^2 bump on (start, stop), zero elsewhere."""
    t = np.asarray(t, float)
    inside = (t > start + 1e-9) & (t < stop - 1e-9)
    return np.where(inside, amp * np.sin(np.pi * (t - start) / (stop - start)) ** 2, 0.0)


def resp_a(t):
    # peak at t=0.15: 1e-5 * sin(pi/2)^2 = 1e-5
    return bump(t, 0.0, 0.3, 1e-5)


def resp_b(t):
    # peak at t=0.25: -6e-6 * sin(pi/2)^2 = -6e-6
    return bump(t, 0.05, 0.45, -6e-6)


def resp_cov(t):
    # per unit of covariate, peak at t=0.20: 4e-6
    return bump(t, 0.1, 0.3, 4e-6)


def make_events(n_times=N_TIMES, step=1, seed=0):
    """Jittered events (20-90 samples apart, times `step`), codes 1 or 2."""
    rng = np.random.RandomState(seed)
    samples = []
    pos = 30
    while pos < n_times // step - 150:
        samples.append(pos * step)
        pos += rng.randint(20, 91)
    events = np.zeros((len(samples), 3), int)
    events[:, 0] = samples
    events[:, 2] = rng.randint(1, 3, len(samples))
    return events


def simulate(events, responses, weights, sfreq=SFREQ, n_times=N_TIMES):
    """Noiseless sum of overlapping responses; weights[i] is one per event."""
    signal = np.zeros(n_times)
    lags = np.arange(-int(sfreq), int(2 * sfreq))
    for response, weight in zip(responses, weights):
        kernel = response(lags / sfreq)
        for sample, w in zip(events[:, 0], weight):
            idx = sample + lags
            ok = (idx >= 0) & (idx < n_times)
            signal[idx[ok]] += w * kernel[ok]
    return np.outer(SCALES, signal)


def make_raw(data, sfreq=SFREQ, names=None, types="eeg"):
    if names is None:
        names = ["E1", "E2"]
    info = mne.create_info(names, sfreq, types)
    return mne.io.RawArray(data, info, verbose=False)


def two_conditions(events, **kwargs):
    weights = [(events[:, 2] == 1).astype(float), (events[:, 2] == 2).astype(float)]
    return simulate(events, [resp_a, resp_b], weights, **kwargs)


def check(evoked, response):
    # expected[ch, i] = SCALES[ch] * response(times[i])
    expected = np.outer(SCALES, response(evoked.times))
    np.testing.assert_allclose(evoked.data, expected, rtol=0, atol=1e-9)


def check_window(evoked, tmin, tmax, sfreq=SFREQ):
    # first time is tmin; last is within one sample of tmax
    assert evoked.times[0] == pytest.approx(tmin)
    assert abs(evoked.times[-1] - tmax) <= 1 / sfreq + 1e-9
    np.testing.assert_allclose(np.diff(evoked.times), 1 / sfreq)


EVENT_ID = dict(a=1, b=2)


def test_returns_dict_of_evokeds_keyed_by_condition():
    events = make_events()
    out = linear_regression_raw(
        make_raw(two_conditions(events)), events, EVENT_ID, tmin=-0.1, tmax=0.5
    )
    assert isinstance(out, dict)
    assert set(out) == {"a", "b"}
    for evoked in out.values():
        assert isinstance(evoked, mne.Evoked)
        assert evoked.ch_names == ["E1", "E2"]
        assert evoked.info["sfreq"] == pytest.approx(SFREQ)
        check_window(evoked, -0.1, 0.5)


def test_recovers_overlapping_responses():
    events = make_events()
    assert np.diff(events[:, 0]).min() < 50  # responses really do overlap
    out = linear_regression_raw(
        make_raw(two_conditions(events)), events, EVENT_ID, tmin=-0.1, tmax=0.5
    )
    check(out["a"], resp_a)
    check(out["b"], resp_b)


def test_default_time_window():
    events = make_events()
    out = linear_regression_raw(make_raw(two_conditions(events)), events, EVENT_ID)
    for name, response in (("a", resp_a), ("b", resp_b)):
        check_window(out[name], -0.1, 1.0)  # documented defaults
        check(out[name], response)


def test_per_condition_time_windows():
    events = make_events()
    out = linear_regression_raw(
        make_raw(two_conditions(events)),
        events,
        EVENT_ID,
        tmin=dict(a=-0.2),
        tmax=dict(a=0.6),
    )
    check_window(out["a"], -0.2, 0.6)
    check_window(out["b"], -0.1, 1.0)  # missing keys use the defaults
    check(out["a"], resp_a)
    check(out["b"], resp_b)


def test_event_id_iterable_merges_codes():
    events = make_events()
    data = simulate(events, [resp_a], [np.ones(len(events))])
    out = linear_regression_raw(
        make_raw(data), events, dict(both=[1, 2]), tmin=-0.1, tmax=0.5
    )
    assert set(out) == {"both"}
    check(out["both"], resp_a)


def test_event_id_none_uses_all_events():
    events = make_events()
    out = linear_regression_raw(
        make_raw(two_conditions(events)), events, None, tmin=-0.1, tmax=0.5
    )
    assert len(out) == 2
    # key names are not documented, so identify by sign of channel E1
    positive, negative = sorted(out.values(), key=lambda e: -e.data[0].sum())
    check(positive, resp_a)
    check(negative, resp_b)


@pytest.mark.parametrize("with_offset", [False, True])
def test_continuous_covariate(with_offset):
    events = make_events()
    rng = np.random.RandomState(1)
    values = rng.uniform(-1, 1, len(events)) + (2.0 if with_offset else 0.0)
    # y = sum over events of [resp_a + value * resp_cov]
    data = simulate(events, [resp_a, resp_cov], [np.ones(len(events)), values])
    out = linear_regression_raw(
        make_raw(data),
        events,
        dict(stim=[1, 2]),
        tmin=-0.1,
        tmax=0.5,
        covariates=dict(x=values),
    )
    assert set(out) == {"stim", "x"}
    check(out["stim"], resp_a)
    check(out["x"], resp_cov)


def test_covariate_specific_time_window():
    events = make_events()
    values = np.random.RandomState(2).uniform(-1, 1, len(events))
    data = simulate(events, [resp_a, resp_cov], [np.ones(len(events)), values])
    out = linear_regression_raw(
        make_raw(data),
        events,
        dict(stim=[1, 2]),
        tmin=dict(x=0.0),
        tmax=dict(x=0.4),
        covariates=dict(x=values),
    )
    check_window(out["x"], 0.0, 0.4)
    check_window(out["stim"], -0.1, 1.0)
    check(out["x"], resp_cov)
    check(out["stim"], resp_a)


def test_decim():
    sfreq, decim = 200.0, 2
    events = make_events(n_times=2 * N_TIMES, step=decim)
    data = two_conditions(events, sfreq=sfreq, n_times=2 * N_TIMES)
    out = linear_regression_raw(
        make_raw(data, sfreq), events, EVENT_ID, tmin=-0.1, tmax=0.5, decim=decim
    )
    for name, response in (("a", resp_a), ("b", resp_b)):
        assert out[name].info["sfreq"] == pytest.approx(100.0)  # 200 / 2
        check_window(out[name], -0.1, 0.5, sfreq=100.0)
        check(out[name], response)


def test_reject_removes_artifact():
    events = make_events()
    data = two_conditions(events)
    data[:, 1040:1060] += 1e-3  # peak-to-peak about 1e-3 > 5e-4
    out = linear_regression_raw(
        make_raw(data),
        events,
        EVENT_ID,
        tmin=-0.1,
        tmax=0.5,
        reject=dict(eeg=5e-4),
        tstep=1.0,
    )
    check(out["a"], resp_a)
    check(out["b"], resp_b)


def test_flat_removes_flat_segment():
    events = make_events()
    data = two_conditions(events)
    data[:, 2000:2200] = 3e-5  # two whole 1 s windows, peak-to-peak 0
    out = linear_regression_raw(
        make_raw(data),
        events,
        EVENT_ID,
        tmin=-0.1,
        tmax=0.5,
        flat=dict(eeg=1e-7),
        tstep=1.0,
    )
    check(out["a"], resp_a)
    check(out["b"], resp_b)


def test_default_picks_good_data_channels():
    events = make_events()
    data = two_conditions(events)
    data = np.vstack([data, data[0], data[0]])
    raw = make_raw(
        data, names=["E1", "E2", "BAD", "EOG"], types=["eeg", "eeg", "eeg", "eog"]
    )
    raw.info["bads"] = ["BAD"]
    out = linear_regression_raw(raw, events, EVENT_ID, tmin=-0.1, tmax=0.5)
    assert out["a"].ch_names == ["E1", "E2"]
    check(out["a"], resp_a)


def test_explicit_picks_include_bad_channel():
    events = make_events()
    raw = make_raw(two_conditions(events))
    raw.info["bads"] = ["E2"]
    out = linear_regression_raw(
        raw, events, EVENT_ID, tmin=-0.1, tmax=0.5, picks=["E2"]
    )
    assert out["a"].ch_names == ["E2"]
    # E2 scale is -2: peak = -2 * 1e-5 = -2e-5
    expected = -2.0 * resp_a(out["a"].times)[np.newaxis]
    np.testing.assert_allclose(out["a"].data, expected, rtol=0, atol=1e-9)


def test_callable_solver():
    events = make_events()
    seen = {}

    def solver(X, Y):
        seen["shape"] = X.shape
        Y = np.asarray(Y)
        # accept either orientation of Y; return (n_channels, n_features)
        if Y.shape == (2, N_TIMES):
            Y = Y.T
        assert Y.shape == (N_TIMES, 2)
        XtX = X.T @ X
        XtX = XtX.toarray() if hasattr(XtX, "toarray") else np.asarray(XtX)
        return np.linalg.solve(XtX, np.asarray(X.T @ Y)).T

    out = linear_regression_raw(
        make_raw(two_conditions(events)),
        events,
        EVENT_ID,
        tmin=-0.1,
        tmax=0.5,
        solver=solver,
    )
    # columns = window length of a + window length of b
    assert seen["shape"] == (N_TIMES, len(out["a"].times) + len(out["b"].times))
    check(out["a"], resp_a)
    check(out["b"], resp_b)


# LOOKS WRONG: `y` has shape (n_channels, n_times) and is solved with dot(X.T, y), expected y of shape (n_times, n_channels), because X.T has n_times columns.
# LOOKS WRONG: the model is written Y = bX with X of shape (n_times, n_features), expected Y = Xb (or Y.T = X b.T), because the dimensions of bX do not conform.
# LOOKS WRONG: the reject example gives grad=4000e-12, mag=4e-11, eeg=40e-5, eog=250e-5, expected about 4000e-13, 4e-12, 40e-6 to 150e-6 and 250e-6, because these are roughly ten times usual M/EEG rejection thresholds.
# NOT SETTLED: whether the first column of `events` includes raw.first_samp; should samples be counted from the start of the recording or of this Raw object?
# NOT SETTLED: how covariates apply to event rows whose codes are not in `event_id`; should those rows still contribute to the covariate predictors or be ignored?
