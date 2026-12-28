import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from tensorflow_probability.substrates import jax as tfp

import numpyro
import numpyro.distributions as dist
from numpyro.contrib.tfp.mcmc import TFPKernel


def shift_by_one(state_parts, seed):
    # Deterministic proposal: every coordinate moves by exactly +1.
    return [part + 1.0 for part in state_parts]


def uphill_potential(z):
    # potential = -log_prob, so log_prob rises by 1000 per unit step upwards
    return -1000.0 * sum(jnp.sum(x) for x in jax.tree_util.tree_leaves(z))


def downhill_potential(z):
    # log_prob falls by 1e6 per unit step upwards
    return 1e6 * sum(jnp.sum(x) for x in jax.tree_util.tree_leaves(z))


def init_state(kernel, init_params=None, model_args=(), model_kwargs=None, seed=0):
    return kernel.init(
        random.PRNGKey(seed),
        num_warmup=0,
        init_params=init_params,
        model_args=model_args,
        model_kwargs={} if model_kwargs is None else model_kwargs,
    )


def position(kernel, state):
    return getattr(state, kernel.sample_field)


def run_chain(kernel, state, num_samples, model_args=(), model_kwargs=None):
    kwargs = {} if model_kwargs is None else model_kwargs

    def body(s, _):
        s = kernel.sample(s, model_args, kwargs)
        return s, position(kernel, s)

    return jax.lax.scan(body, state, None, length=num_samples)[1]


@pytest.mark.parametrize(
    "kernel_class",
    [tfp.mcmc.RandomWalkMetropolis, tfp.mcmc.UncalibratedRandomWalk],
)
def test_sample_takes_favourable_proposal(kernel_class):
    kernel = TFPKernel[kernel_class](
        potential_fn=uphill_potential, new_state_fn=shift_by_one
    )
    state = init_state(kernel, init_params=jnp.array([0.5, -2.0]))
    new_state = kernel.sample(state, (), {})
    # [0.5 + 1, -2.0 + 1] = [1.5, -1.0]
    np.testing.assert_allclose(position(kernel, new_state), [1.5, -1.0], rtol=1e-6)


@pytest.mark.parametrize(
    "kernel_class",
    [tfp.mcmc.RandomWalkMetropolis, tfp.mcmc.UncalibratedRandomWalk],
)
def test_sample_rejects_very_unfavourable_proposal(kernel_class):
    # The uncalibrated kernel must be wrapped in MetropolisHastings to reject.
    kernel = TFPKernel[kernel_class](
        potential_fn=downhill_potential, new_state_fn=shift_by_one
    )
    state = init_state(kernel, init_params=jnp.array([0.5, -2.0]))
    new_state = kernel.sample(state, (), {})
    # log acceptance = -1e6 * 2 = -2e6, so the chain stays at [0.5, -2.0]
    np.testing.assert_allclose(position(kernel, new_state), [0.5, -2.0], rtol=1e-6)


def test_sample_continues_from_the_returned_state():
    kernel = TFPKernel[tfp.mcmc.RandomWalkMetropolis](
        potential_fn=uphill_potential, new_state_fn=shift_by_one
    )
    state = init_state(kernel, init_params=jnp.array([0.0]))
    for _ in range(3):
        state = kernel.sample(state, (), {})
    # 0 + 1 + 1 + 1 = 3
    np.testing.assert_allclose(position(kernel, state), [3.0], rtol=1e-6)


def test_sample_preserves_collection_structure():
    kernel = TFPKernel[tfp.mcmc.RandomWalkMetropolis](
        potential_fn=uphill_potential, new_state_fn=shift_by_one
    )
    init_params = {"a": jnp.array(0.5), "b": jnp.array([[1.0, 2.0], [3.0, 4.0]])}
    state = init_state(kernel, init_params=init_params)
    new_state = kernel.sample(state, (), {})
    z = position(kernel, new_state)
    assert set(z.keys()) == {"a", "b"}
    assert z["a"].shape == ()
    assert z["b"].shape == (2, 2)
    # every entry moves by +1
    np.testing.assert_allclose(z["a"], 1.5, rtol=1e-6)
    np.testing.assert_allclose(z["b"], [[2.0, 3.0], [4.0, 5.0]], rtol=1e-6)


def test_sample_returns_same_state_type_and_leaves_input_unchanged():
    kernel = TFPKernel[tfp.mcmc.RandomWalkMetropolis](
        potential_fn=uphill_potential, new_state_fn=shift_by_one
    )
    state = init_state(kernel, init_params=jnp.array([0.0]))
    new_state = kernel.sample(state, (), {})
    assert type(new_state) is type(state)
    np.testing.assert_allclose(position(kernel, state), [0.0])


def test_sample_is_reproducible_from_the_same_state():
    kernel = TFPKernel[tfp.mcmc.RandomWalkMetropolis](
        potential_fn=lambda z: 0.0 * jnp.sum(z)
    )
    state = init_state(kernel, init_params=jnp.zeros(3))
    first = kernel.sample(state, (), {})
    second = kernel.sample(state, (), {})
    np.testing.assert_array_equal(position(kernel, first), position(kernel, second))


def test_sample_uses_fresh_randomness_on_each_step():
    # Flat target: every proposal is accepted, so differences are the proposals.
    kernel = TFPKernel[tfp.mcmc.RandomWalkMetropolis](
        potential_fn=lambda z: 0.0 * jnp.sum(z)
    )
    state0 = init_state(kernel, init_params=jnp.zeros(3))
    state1 = kernel.sample(state0, (), {})
    state2 = kernel.sample(state1, (), {})
    step1 = position(kernel, state1) - position(kernel, state0)
    step2 = position(kernel, state2) - position(kernel, state1)
    assert not np.allclose(step1, 0.0)
    assert not np.allclose(step1, step2)


def test_sample_under_jit_matches_eager():
    kernel = TFPKernel[tfp.mcmc.HamiltonianMonteCarlo](
        potential_fn=lambda z: 0.5 * jnp.sum(z**2),
        step_size=0.3,
        num_leapfrog_steps=3,
    )
    state = init_state(kernel, init_params=jnp.array([1.0, -1.0]))
    eager = kernel.sample(state, (), {})
    jitted = jax.jit(lambda s: kernel.sample(s, (), {}))(state)
    np.testing.assert_allclose(
        position(kernel, eager), position(kernel, jitted), rtol=1e-5
    )


def test_sample_uncalibrated_hmc_rejects_divergent_trajectory():
    kernel = TFPKernel[tfp.mcmc.UncalibratedHamiltonianMonteCarlo](
        potential_fn=lambda z: 0.5 * jnp.sum(z**2),
        step_size=100.0,
        num_leapfrog_steps=3,
    )
    state = init_state(kernel, init_params=jnp.array([1.0, -1.0]))
    new_state = kernel.sample(state, (), {})
    # step 100 on a unit Gaussian is unstable: energy explodes, so MH rejects
    np.testing.assert_allclose(position(kernel, new_state), [1.0, -1.0], rtol=1e-6)


def test_sample_targets_exp_of_negative_potential():
    kernel = TFPKernel[tfp.mcmc.HamiltonianMonteCarlo](
        potential_fn=lambda z: 0.5 * jnp.sum(((z - 3.0) / 0.5) ** 2),
        step_size=0.15,
        num_leapfrog_steps=5,
    )
    state = init_state(kernel, init_params=jnp.array(3.0))
    samples = run_chain(kernel, state, 4000)
    # exp(-U) is Normal(mean=3, sd=0.5)
    np.testing.assert_allclose(np.mean(samples), 3.0, atol=0.06)
    np.testing.assert_allclose(np.std(samples), 0.5, atol=0.06)


def normal_model(y):
    x = numpyro.sample("x", dist.Normal(0.0, 1.0))
    numpyro.sample("obs", dist.Normal(x, 1.0), obs=y)


@pytest.mark.parametrize("use_kwargs", [False, True])
def test_sample_targets_model_posterior(use_kwargs):
    model_args = () if use_kwargs else (2.0,)
    model_kwargs = {"y": 2.0} if use_kwargs else {}
    kernel = TFPKernel[tfp.mcmc.HamiltonianMonteCarlo](
        model=normal_model, step_size=0.25, num_leapfrog_steps=5
    )
    state = init_state(kernel, model_args=model_args, model_kwargs=model_kwargs)
    samples = run_chain(kernel, state, 4000, model_args, model_kwargs)["x"][500:]
    # posterior precision = 1 + 1 = 2; mean = 2.0 / 2 = 1.0; sd = sqrt(1/2) = 0.7071
    np.testing.assert_allclose(np.mean(samples), 1.0, atol=0.08)
    np.testing.assert_allclose(np.std(samples), 0.7071, atol=0.08)


# LOOKS WRONG: `model` is described as containing "Pyro" primitives, I would expect "NumPyro" primitives, because the link given is numpyro.primitives.

# NOT SETTLED: `sample` takes model_args and model_kwargs that may differ from those given to `init`; should the next step target the posterior for the new arguments or the original ones?
