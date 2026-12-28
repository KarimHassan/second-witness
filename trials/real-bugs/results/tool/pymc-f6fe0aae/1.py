import logging

import numpy as np
import pymc as pm
import pytest
from pymc.backends.base import MultiTrace
from pymc.backends.zarr import ZarrTrace
from pymc.sampling.mcmc import sample

FAST = dict(cores=1, progressbar=False, compute_convergence_checks=False)


def normal_model():
    with pm.Model() as model:
        x = pm.Normal("x", 0.0, 1.0)
        pm.Deterministic("twice", 2 * x)
    return model


def quick(model, **kwargs):
    options = dict(draws=30, tune=20, chains=2, random_seed=123, **FAST)
    options.update(kwargs)
    with model:
        if "step" not in options:
            options["step"] = pm.Metropolis()
        return sample(**options)


def test_posterior_has_requested_chains_and_draws():
    idata = quick(normal_model(), chains=3, draws=40)
    # chains=3, draws=40; 20 tuning draws are discarded by default
    assert idata.posterior["x"].shape == (3, 40)


def test_deterministics_are_stored_and_consistent():
    idata = quick(normal_model())
    # twice = 2 * x for every draw
    np.testing.assert_allclose(
        idata.posterior["twice"].values, 2 * idata.posterior["x"].values
    )


def test_var_names_restricts_stored_variables():
    idata = quick(normal_model(), var_names=["x"])
    assert set(idata.posterior.data_vars) == {"x"}


def test_default_number_of_draws_is_1000():
    with normal_model():
        idata = sample(tune=10, chains=1, step=pm.Metropolis(), random_seed=1, **FAST)
    # documented default draws = 1000
    assert idata.posterior["x"].shape == (1, 1000)


def test_default_tune_is_1000():
    trace = quick(
        normal_model(),
        tune=None,
        draws=10,
        chains=1,
        discard_tuned_samples=False,
        return_inferencedata=False,
    )
    # default tune 1000 + draws 10 = 1010
    assert len(trace) == 1010


def test_default_chains_is_two_when_one_core():
    idata = quick(normal_model(), chains=None, cores=1)
    # max(cores=1, 2) = 2
    assert idata.posterior.sizes["chain"] == 2


def test_default_chains_equals_cores_when_larger_than_two():
    idata = quick(normal_model(), chains=None, cores=3)
    # max(cores=3, 2) = 3
    assert idata.posterior.sizes["chain"] == 3


def test_return_multitrace():
    trace = quick(normal_model(), return_inferencedata=False)
    assert isinstance(trace, MultiTrace)
    assert trace.nchains == 2
    # tuning discarded: 30 draws per chain
    assert len(trace) == 30
    # 2 chains * 30 draws = 60
    assert trace["x"].shape == (60,)


def test_keep_tuned_samples_in_multitrace():
    trace = quick(
        normal_model(), discard_tuned_samples=False, return_inferencedata=False
    )
    # tune 20 + draws 30 = 50
    assert len(trace) == 50


def test_same_seed_gives_same_draws():
    model = normal_model()
    first = quick(model, random_seed=42)
    second = quick(model, random_seed=42)
    np.testing.assert_array_equal(
        first.posterior["x"].values, second.posterior["x"].values
    )


def test_different_seeds_give_different_draws():
    model = normal_model()
    first = quick(model, random_seed=1)
    second = quick(model, random_seed=2)
    assert not np.array_equal(
        first.posterior["x"].values, second.posterior["x"].values
    )


def test_generator_is_accepted_as_seed():
    idata = quick(normal_model(), random_seed=np.random.default_rng(5))
    assert idata.posterior["x"].shape == (2, 30)


def test_legacy_random_state_raises_type_error():
    with pytest.raises(TypeError):
        quick(normal_model(), random_seed=np.random.RandomState(1))


def test_model_argument_without_context():
    model = normal_model()
    with model:
        step = pm.Metropolis()
    idata = sample(draws=25, tune=10, chains=2, step=step, model=model, **FAST)
    assert idata.posterior["x"].shape == (2, 25)


def test_warning_stat_is_dropped_by_default():
    idata = quick(normal_model(), step=None, nuts_sampler="pymc")
    assert "warning" not in idata.sample_stats.data_vars


def test_callback_is_called_for_every_sample():
    chains_seen = []

    def callback(trace, draw):
        chains_seen.append(draw.chain)

    quick(normal_model(), callback=callback)
    # 2 chains * (20 tune + 30 draws) = 100 samples
    assert len(chains_seen) == 100
    # 20 + 30 = 50 samples in each chain
    assert chains_seen.count(0) == 50
    assert chains_seen.count(1) == 50


def test_keyboard_interrupt_in_callback_stops_sampling():
    calls = []

    def callback(trace, draw):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt

    try:
        quick(normal_model(), callback=callback)
    except KeyboardInterrupt:
        pass
    # interrupted at the 5th call, so nothing further is sampled
    assert len(calls) == 5


def test_quiet_suppresses_pymc_logging(caplog):
    caplog.set_level(logging.DEBUG)
    model = normal_model()
    caplog.clear()
    quick(model, quiet=True, progressbar=True, compute_convergence_checks=True)
    messages = [r.getMessage() for r in caplog.records if r.name.startswith("pymc")]
    assert messages == []


def test_nuts_options_are_forwarded_to_step():
    idata = quick(
        normal_model(), step=None, nuts_sampler="pymc", nuts={"max_treedepth": 2}
    )
    # no trajectory tree may be deeper than the requested maximum of 2
    assert int(idata.sample_stats["tree_depth"].max()) <= 2


def test_discrete_variable_gets_step_assigned():
    with pm.Model():
        pm.Bernoulli("b", p=0.5)
        idata = sample(draws=50, tune=20, chains=2, random_seed=3, **FAST)
    assert idata.posterior["b"].shape == (2, 50)
    assert set(np.unique(idata.posterior["b"].values)) <= {0, 1}


def test_beta_binomial_posterior_moments():
    with pm.Model():
        p = pm.Beta("p", alpha=2, beta=2)
        pm.Binomial("y", n=100, p=p, observed=61)
        idata = sample(
            draws=2000,
            tune=1000,
            chains=2,
            nuts_sampler="pymc",
            random_seed=2024,
            **FAST,
        )
    values = idata.posterior["p"].values
    # posterior is Beta(2 + 61, 2 + 100 - 61) = Beta(63, 41)
    # mean = 63 / 104 = 0.605769
    assert values.mean() == pytest.approx(0.605769, abs=0.006)
    # sd = sqrt(63 * 41 / (104**2 * 105)) = sqrt(2583 / 1135680) = 0.047690
    assert values.std() == pytest.approx(0.047690, abs=0.005)


def test_normal_normal_posterior_moments():
    with pm.Model():
        mu = pm.Normal("mu", 0.0, 1.0)
        pm.Normal("y", mu, 1.0, observed=np.array([1.0, 2.0, 3.0]))
        idata = sample(
            draws=2000,
            tune=1000,
            chains=2,
            nuts_sampler="pymc",
            random_seed=99,
            **FAST,
        )
    values = idata.posterior["mu"].values
    # precision = 1 + 3 = 4; mean = (1 + 2 + 3) / 4 = 1.5
    assert values.mean() == pytest.approx(1.5, abs=0.06)
    # sd = sqrt(1 / 4) = 0.5
    assert values.std() == pytest.approx(0.5, abs=0.05)


def test_zarr_trace_receives_the_samples():
    zarr = pytest.importorskip("zarr")
    store = zarr.storage.MemoryStore()
    quick(normal_model(), trace=ZarrTrace(store=store))
    root = zarr.open_group(store, mode="r")
    # 2 chains, 30 draws; tuning draws are not part of the posterior
    assert root["posterior"]["x"].shape == (2, 30)


def test_backend_and_compile_mode_cannot_be_combined():
    with pytest.raises(Exception):
        quick(normal_model(), backend="c", compile_kwargs={"mode": "FAST_COMPILE"})


def test_model_without_free_variables_is_rejected():
    with pm.Model():
        pm.Normal("y", 0.0, 1.0, observed=1.0)
        with pytest.raises(Exception):
            sample(draws=10, tune=10, chains=1, **FAST)


# LOOKS WRONG: `return_inferencedata` is said to select either InferenceData (True) or MultiTrace (False), but I would expect it to mention the ZarrTrace exception, because the Returns section says a ZarrTrace can be returned.
# LOOKS WRONG: `jitter_max_retries` is described as creating an initial "matrix" with uniform jitter that yields a finite probability, but I would expect initial "point", because a probability is evaluated at parameter values.

# NOT SETTLED: With a ZarrTrace passed as `trace` and the default `return_inferencedata=True`, should `sample` return the ZarrTrace or an InferenceData/DataTree?
