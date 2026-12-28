import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from tensorflow_probability.substrates.jax import mcmc as tfmcmc

import numpyro
import numpyro.distributions as dist
from numpyro.contrib.tfp.mcmc import TFPKernel

BURN_IN = 500


def _std_normal_potential(z):
    return 0.5 * jnp.sum(z**2)


def _position(kernel, state):
    return getattr(state, kernel.sample_field)


def _run(kernel, state, num_steps, model_args=(), model_kwargs=None):
    model_kwargs = {} if model_kwargs is None else model_kwargs

    @jax.jit
    def scan(initial):
        def body(current, _):
            following = kernel.sample(current, model_args, model_kwargs)
            return following, _position(kernel, following)

        return jax.lax.scan(body, initial, None, length=num_steps)

    return scan(state)


def _hmc(potential_fn=_std_normal_potential, step_size=0.5, num_leapfrog_steps=3):
    return TFPKernel[tfmcmc.HamiltonianMonteCarlo](
        potential_fn=potential_fn,
        step_size=step_size,
        num_leapfrog_steps=num_leapfrog_steps,
    )


def test_sample_returns_state_with_same_structure_shapes_and_dtypes():
    kernel = _hmc()
    state = kernel.init(random.PRNGKey(0), 0, init_params=jnp.array([0.3, -0.7]))
    following = kernel.sample(state, (), {})

    assert type(following) is type(state)
    assert jax.tree_util.tree_structure(following) == jax.tree_util.tree_structure(
        state
    )
    for before, after in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(following)
    ):
        assert jnp.shape(before) == jnp.shape(after)
        assert jnp.result_type(before) == jnp.result_type(after)


def test_sample_from_same_state_is_reproducible():
    kernel = _hmc()
    state = kernel.init(random.PRNGKey(1), 0, init_params=jnp.array([0.3, -0.7]))
    first = kernel.sample(state, (), {})
    second = kernel.sample(state, (), {})

    np.testing.assert_array_equal(
        np.asarray(_position(kernel, first)), np.asarray(_position(kernel, second))
    )


def test_successive_samples_keep_moving():
    # Small step size: energy error is tiny, so nearly every proposal is accepted.
    kernel = _hmc(step_size=0.1)
    state = kernel.init(random.PRNGKey(2), 0, init_params=jnp.array([0.3, -0.7]))
    _, draws = _run(kernel, state, 20)
    steps = np.abs(np.diff(np.asarray(draws), axis=0)).sum(axis=1)

    assert np.all(np.isfinite(draws))
    assert np.mean(steps > 0) > 0.9


def test_hopeless_proposals_are_rejected_and_position_is_unchanged():
    kernel = _hmc(step_size=100.0)
    start = np.array([0.3, -0.7], dtype=np.float32)
    state = kernel.init(random.PRNGKey(3), 0, init_params=jnp.array(start))
    _, draws = _run(kernel, state, 10)

    # A step of 100 on a unit normal gives an enormous energy error,
    # so each transition stays at the current point.
    np.testing.assert_allclose(np.asarray(draws), np.tile(start, (10, 1)), rtol=1e-6)


def test_hmc_targets_exp_of_negative_potential():
    loc = jnp.array([1.0, -2.0])
    scale = jnp.array([1.0, 0.5])

    def potential_fn(z):
        return 0.5 * jnp.sum(((z - loc) / scale) ** 2)

    kernel = _hmc(potential_fn, step_size=0.4, num_leapfrog_steps=3)
    state = kernel.init(random.PRNGKey(4), 0, init_params=jnp.zeros(2))
    _, draws = _run(kernel, state, 8000)
    draws = np.asarray(draws)[BURN_IN:]

    # exp(-U) is Normal(loc, scale): means [1, -2]
    np.testing.assert_allclose(draws.mean(axis=0), [1.0, -2.0], atol=0.1)
    # standard deviations [1, 0.5]
    np.testing.assert_allclose(draws.std(axis=0), [1.0, 0.5], rtol=0.1)


def test_nuts_targets_exp_of_negative_potential():
    def potential_fn(z):
        return 0.5 * jnp.sum((z - 3.0) ** 2)

    kernel = TFPKernel[tfmcmc.NoUTurnSampler](potential_fn=potential_fn, step_size=0.5)
    state = kernel.init(random.PRNGKey(5), 0, init_params=jnp.zeros(2))
    _, draws = _run(kernel, state, 4000)
    draws = np.asarray(draws)[BURN_IN:]

    # exp(-U) is Normal(3, 1) in each coordinate
    np.testing.assert_allclose(draws.mean(axis=0), [3.0, 3.0], atol=0.12)
    np.testing.assert_allclose(draws.var(axis=0), [1.0, 1.0], atol=0.15)


def test_random_walk_metropolis_targets_standard_normal():
    kernel = TFPKernel[tfmcmc.RandomWalkMetropolis](potential_fn=_std_normal_potential)
    state = kernel.init(random.PRNGKey(6), 0, init_params=jnp.zeros(1))
    _, draws = _run(kernel, state, 20000)
    draws = np.asarray(draws)[BURN_IN:]

    # exp(-z^2 / 2) is Normal(0, 1)
    np.testing.assert_allclose(draws.mean(), 0.0, atol=0.1)
    np.testing.assert_allclose(draws.var(), 1.0, atol=0.12)


@pytest.mark.parametrize(
    "kernel_class, kwargs",
    [
        (
            tfmcmc.UncalibratedHamiltonianMonteCarlo,
            {"step_size": 1.5, "num_leapfrog_steps": 1},
        ),
        (tfmcmc.UncalibratedLangevin, {"step_size": 1.5}),
    ],
)
def test_uncalibrated_kernel_is_metropolis_corrected(kernel_class, kwargs):
    kernel = TFPKernel[kernel_class](potential_fn=_std_normal_potential, **kwargs)
    state = kernel.init(random.PRNGKey(7), 0, init_params=jnp.zeros(1))
    _, draws = _run(kernel, state, 20000)
    draws = np.asarray(draws)[BURN_IN:]

    # With Metropolis-Hastings the variance is 1.
    # Without it, step 1.5 gives 1 / (1 - 1.5^2 / 4) = 2.29 (HMC, one leapfrog step)
    # and 1.5^2 / (1 - (1 - 1.5^2 / 2)^2) = 2.29 (Langevin).
    np.testing.assert_allclose(draws.mean(), 0.0, atol=0.1)
    np.testing.assert_allclose(draws.var(), 1.0, atol=0.12)


def test_dict_positions_are_preserved_and_target_each_entry():
    def potential_fn(z):
        return 0.5 * jnp.sum((z["a"] - 1.0) ** 2) + 0.5 * jnp.sum((z["b"] + 1.0) ** 2)

    kernel = _hmc(potential_fn)
    init_params = {"a": jnp.zeros(()), "b": jnp.zeros(2)}
    state = kernel.init(random.PRNGKey(8), 0, init_params=init_params)
    final, draws = _run(kernel, state, 6000)

    assert set(_position(kernel, final)) == {"a", "b"}
    assert _position(kernel, final)["a"].shape == ()
    assert _position(kernel, final)["b"].shape == (2,)
    # exp(-U): a ~ Normal(1, 1), each b ~ Normal(-1, 1)
    np.testing.assert_allclose(np.mean(draws["a"][BURN_IN:]), 1.0, atol=0.1)
    np.testing.assert_allclose(
        np.mean(draws["b"][BURN_IN:], axis=0), [-1.0, -1.0], atol=0.1
    )


@pytest.mark.parametrize("use_kwargs", [False, True])
def test_model_arguments_determine_the_posterior(use_kwargs):
    def model(y):
        theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
        numpyro.sample("y", dist.Normal(theta, 1.0), obs=y)

    y = jnp.full(4, 2.0)
    model_args = () if use_kwargs else (y,)
    model_kwargs = {"y": y} if use_kwargs else {}
    kernel = TFPKernel[tfmcmc.HamiltonianMonteCarlo](
        model, step_size=0.25, num_leapfrog_steps=3
    )
    state = kernel.init(
        random.PRNGKey(9), 0, model_args=model_args, model_kwargs=model_kwargs
    )
    _, draws = _run(kernel, state, 6000, model_args, model_kwargs)
    theta = np.asarray(draws["theta"])[BURN_IN:]

    # posterior precision = 1 + 4 = 5, so variance = 1 / 5 = 0.2
    # posterior mean = (4 * 2) / 5 = 1.6
    np.testing.assert_allclose(theta.mean(), 1.6, atol=0.05)
    np.testing.assert_allclose(theta.var(), 0.2, atol=0.03)


def test_constrained_latent_has_correct_distribution_after_postprocessing():
    def model():
        numpyro.sample("rate", dist.Exponential(2.0))

    kernel = TFPKernel[tfmcmc.NoUTurnSampler](model, step_size=0.8)
    state = kernel.init(random.PRNGKey(10), 0, model_args=(), model_kwargs={})
    _, draws = _run(kernel, state, 8000)
    constrain = kernel.postprocess_fn((), {})
    rate = np.asarray(jax.vmap(constrain)(draws)["rate"])[BURN_IN:]

    assert np.all(rate > 0)
    # Exponential(2): mean = 1 / 2 = 0.5, variance = 1 / 2^2 = 0.25
    np.testing.assert_allclose(rate.mean(), 0.5, atol=0.05)
    np.testing.assert_allclose(rate.var(), 0.25, atol=0.08)


# NOT SETTLED: `sample` may receive model_args or model_kwargs that differ from those given to `init`; should the transition then target the new data, including any cached log density in the state?
