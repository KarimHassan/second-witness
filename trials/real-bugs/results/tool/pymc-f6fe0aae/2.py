import logging

import numpy as np
import pytest
import pymc as pm
import xarray as xr

from pymc.backends.base import MultiTrace
from pymc.sampling.mcmc import sample

BASE = dict(cores=1, progressbar=False, compute_convergence_checks=False, nuts_sampler="pymc")


def normal_model():
    with pm.Model() as model:
        pm.Normal("x", 0.0, 1.0)
    return model


def rich_model():
    with pm.Model() as model:
        x = pm.Normal("x")
        pm.HalfNormal("s")
        pm.Deterministic("d", 2 * x)
    return model


def quick(model, **kwargs):
    options = {**BASE, "draws": 20, "tune": 30, "chains": 2, "random_seed": 123}
    options.update(kwargs)
    with model:
        options.setdefault("step", pm.Metropolis())
        return sample(**options)


def test_default_draws_tune_and_chains():
    calls = []
    with normal_model():
        idata = sample(
            step=pm.Metropolis(),
            callback=lambda trace, draw: calls.append(draw.chain),
            random_seed=1,
            **BASE,
        )
    # chains = max(cores=1, 2) = 2; draws default = 1000
    assert idata.posterior["x"].shape == (2, 1000)
    # every sample: 2 chains * (1000 tune + 1000 draws) = 4000
    assert len(calls) == 4000


def test_default_chains_follows_cores_when_larger():
    with normal_model():
        idata = sample(
            draws=10,
            tune=10,
            cores=3,
            step=pm.Metropolis(),
            progressbar=False,
            compute_convergence_checks=False,
            random_seed=2,
        )
    # chains = max(cores=3, 2) = 3
    assert idata.posterior["x"].shape == (3, 10)


def test_returns_datatree_by_default():
    idata = quick(normal_model())
    assert isinstance(idata, xr.DataTree)
    # (chains, draws) = (2, 20); 30 tuning draws are discarded
    assert idata.posterior["x"].shape == (2, 20)


def test_returns_multitrace_when_requested():
    trace = quick(normal_model(), return_inferencedata=False)
    assert isinstance(trace, MultiTrace)
    assert trace.nchains == 2
    assert len(trace) == 20  # draws only, tuning discarded
    assert trace.get_values("x").shape == (40,)  # 2 chains * 20 draws


def test_tuned_samples_kept_when_not_discarded():
    trace = quick(normal_model(), return_inferencedata=False, discard_tuned_samples=False)
    assert len(trace) == 50  # 30 tune + 20 draws


def test_stores_free_variables_and_deterministics_by_default():
    idata = quick(rich_model())
    assert {"x", "s", "d"} <= set(idata.posterior.data_vars)
    np.testing.assert_allclose(idata.posterior["d"], 2 * idata.posterior["x"])  # d = 2x
    assert np.all(idata.posterior["s"] > 0)  # HalfNormal support


def test_var_names_limits_stored_variables():
    idata = quick(rich_model(), var_names=["d"])
    assert set(idata.posterior.data_vars) == {"d"}


@pytest.mark.parametrize("make_seed", [lambda: 42, lambda: np.random.default_rng(42)])
def test_same_seed_reproduces_draws(make_seed):
    first = quick(normal_model(), random_seed=make_seed())
    second = quick(normal_model(), random_seed=make_seed())
    np.testing.assert_array_equal(first.posterior["x"], second.posterior["x"])


def test_chains_use_independent_streams():
    idata = quick(normal_model(), draws=100)
    values = idata.posterior["x"].values
    assert not np.array_equal(values[0], values[1])


def test_random_state_raises_type_error():
    with pytest.raises(TypeError):
        quick(normal_model(), random_seed=np.random.RandomState(1))


def test_conjugate_normal_posterior_with_nuts():
    with pm.Model():
        mu = pm.Normal("mu", 0.0, 1.0)
        pm.Normal("y", mu, 1.0, observed=np.array([1.0, 2.0, 3.0, 4.0]))
        idata = sample(draws=1000, tune=1000, chains=2, random_seed=3, **BASE)
    values = idata.posterior["mu"].values
    # precision = 1 + 4 = 5; mean = (1+2+3+4)/5 = 2
    assert values.mean() == pytest.approx(2.0, abs=0.08)
    # sd = sqrt(1/5) = 0.4472
    assert values.std() == pytest.approx(0.4472, abs=0.06)


def test_beta_binomial_posterior_from_example():
    with pm.Model():
        p = pm.Beta("p", alpha=2, beta=2)
        pm.Binomial("y", n=100, p=p, observed=61)
        idata = sample(draws=1000, tune=1000, chains=2, random_seed=4, **BASE)
    values = idata.posterior["p"].values
    # posterior Beta(2+61, 2+39) = Beta(63, 41); mean = 63/104 = 0.6058
    assert values.mean() == pytest.approx(0.6058, abs=0.01)
    # sd = sqrt(63*41 / (104**2 * 105)) = 0.0477
    assert values.std() == pytest.approx(0.0477, abs=0.007)


def test_discrete_and_continuous_variables_get_step_methods():
    with pm.Model():
        pm.Bernoulli("b", p=0.3)
        pm.Normal("x")
        idata = sample(draws=1000, tune=500, chains=2, random_seed=5, **BASE)
    b = idata.posterior["b"].values
    assert set(np.unique(b)) <= {0, 1}
    assert b.mean() == pytest.approx(0.3, abs=0.08)  # E[Bernoulli(0.3)] = 0.3
    assert idata.posterior["x"].shape == (2, 1000)


def test_partial_step_assigns_remaining_variables():
    with pm.Model():
        x = pm.Normal("x")
        pm.Normal("z")
        idata = sample(
            draws=50, tune=50, chains=1, step=pm.Metropolis([x]), random_seed=6, **BASE
        )
    assert np.unique(idata.posterior["z"].values).size > 1


@pytest.mark.parametrize(
    "initvals, expected",
    [
        ({"x": 3.0}, [3.0, 3.0]),
        ([{"x": -2.0}, {"x": 2.0}], [-2.0, 2.0]),
    ],
)
def test_initvals_set_starting_point(initvals, expected):
    with normal_model():
        # proposal scale is tiny, so draws stay at the starting point
        step = pm.Metropolis(S=np.array([1.0]), scaling=1e-10, tune=False)
        idata = sample(
            draws=5, tune=0, chains=2, step=step, initvals=initvals, random_seed=7, **BASE
        )
    for chain, start in enumerate(expected):
        np.testing.assert_allclose(idata.posterior["x"].values[chain], start, atol=1e-6)


def test_model_argument_without_context():
    model = normal_model()
    idata = sample(draws=15, tune=15, chains=2, model=model, random_seed=8, **BASE)
    assert idata.posterior["x"].shape == (2, 15)


def test_model_without_free_variables_raises():
    with pm.Model():
        pm.Normal("y", 0.0, 1.0, observed=np.array([0.5]))
        with pytest.raises(Exception):
            sample(draws=5, tune=5, chains=1, **BASE)


def test_callback_called_for_every_sample_of_each_chain():
    chains_seen = []
    quick(normal_model(), callback=lambda trace, draw: chains_seen.append(draw.chain))
    # each chain: 30 tune + 20 draws = 50
    assert chains_seen.count(0) == 50
    assert chains_seen.count(1) == 50
    assert len(chains_seen) == 100


def test_keyboard_interrupt_in_callback_stops_sampling():
    calls = []

    def callback(trace, draw):
        calls.append(1)
        if len(calls) == 40:
            raise KeyboardInterrupt

    trace = quick(
        normal_model(),
        draws=200,
        tune=10,
        chains=1,
        callback=callback,
        return_inferencedata=False,
    )
    assert len(calls) == 40
    # at most 40 - 10 tune = 30 posterior draws exist
    assert len(trace) <= 30


def test_warning_stat_dropped_by_default():
    with normal_model():
        idata = sample(draws=20, tune=20, chains=2, random_seed=9, **BASE)
    assert "warning" not in idata.sample_stats.data_vars


@pytest.mark.parametrize("key", ["nuts"])
def test_nuts_keyword_arguments_reach_step_method(key):
    with normal_model():
        idata = sample(
            draws=30, tune=30, chains=1, random_seed=10, **{key: {"max_treedepth": 1}}, **BASE
        )
    assert int(idata.sample_stats["tree_depth"].max()) <= 1  # requested maximum = 1


def test_idata_kwargs_forwarded():
    with pm.Model():
        mu = pm.Normal("mu")
        pm.Normal("y", mu, 1.0, observed=np.array([0.0, 1.0, 2.0]))
        idata = sample(
            draws=10,
            tune=10,
            chains=2,
            random_seed=11,
            idata_kwargs={"log_likelihood": True},
            **BASE,
        )
    # (chains, draws, observations) = (2, 10, 3)
    assert idata.log_likelihood["y"].shape == (2, 10, 3)


def test_quiet_suppresses_logs_and_progress(capsys, caplog):
    with caplog.at_level(logging.DEBUG):
        quick(normal_model(), quiet=True, progressbar=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert [r for r in caplog.records if r.name.startswith("pymc")] == []


def test_backend_and_compile_mode_cannot_be_combined():
    with pytest.raises(Exception):
        quick(normal_model(), backend="c", compile_kwargs={"mode": "FAST_COMPILE"})


def test_zarr_trace_is_returned_when_supplied():
    pytest.importorskip("zarr")
    from pymc.backends.zarr import ZarrTrace

    result = quick(normal_model(), trace=ZarrTrace())
    assert isinstance(result, ZarrTrace)
    assert len(result.straces) == 2  # one per chain


# LOOKS WRONG: `initvals` keys "should be names of transformed random variables", I would expect model variable names (e.g. "s", not "s_log__") to be accepted, because `Model.initial_values` is defined per random variable.
# LOOKS WRONG: the Returns section and `return_inferencedata` name `arviz.InferenceData`, while the signature says `DataTree`; I would expect one type to be documented, because code written for one interface may not work on the other.

# NOT SETTLED: with `discard_tuned_samples=False` and `return_inferencedata=True`, are tuning draws put in `posterior` or in a separate `warmup_posterior` group, and does this depend on `idata_kwargs`?
# NOT SETTLED: are `initvals` values for constrained variables given on the natural scale or on the transformed scale?
