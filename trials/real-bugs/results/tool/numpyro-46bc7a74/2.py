import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import pytest

import numpyro
import numpyro.distributions as dist
from numpyro.infer.sa import SA

numpyro.enable_x64()

MEAN = np.array([1.0, -2.0])
COV = np.array([[1.0, 1.2], [1.2, 4.0]])
PREC = np.linalg.inv(COV)


def potential(z):
    d = z - jnp.asarray(MEAN)
    return 0.5 * d @ jnp.asarray(PREC) @ d


def expected_potential(z):
    d = np.asarray(z) - MEAN
    # U(z) = 0.5 * (z - mean)^T cov^-1 (z - mean)
    return 0.5 * d @ PREC @ d


def make(num_warmup=100, seed=0, **kwargs):
    kernel = SA(potential_fn=potential, **kwargs)
    state = kernel.init(
        random.PRNGKey(seed),
        num_warmup,
        init_params=jnp.zeros(2),
        model_args=(),
        model_kwargs={},
    )
    return kernel, state


def trajectory(kernel, state, n):
    step = jax.jit(lambda s: kernel.sample(s, (), {}))
    states = [state]
    for _ in range(n):
        states.append(step(states[-1]))
    return states


def contains(rows, row):
    return bool(np.any(np.all(np.isclose(rows, row, rtol=0, atol=1e-10), axis=1)))


def test_returns_same_state_structure():
    kernel, state = make()
    new = kernel.sample(state, (), {})
    assert type(new) is type(state)
    assert jax.tree_util.tree_structure(new) == jax.tree_util.tree_structure(state)
    for a, b in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(new)):
        assert jnp.shape(a) == jnp.shape(b)


def test_iteration_counter_advances_by_one():
    kernel, state = make()
    states = trajectory(kernel, state, 5)
    for k, s in enumerate(states):
        # k calls to sample: i = initial i + k
        assert int(s.i) == int(state.i) + k


def test_deterministic_given_state():
    kernel, state = make()
    a = kernel.sample(state, (), {})
    b = kernel.sample(state, (), {})
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_rng_key_advances():
    kernel, state = make()
    new = kernel.sample(state, (), {})
    assert not np.array_equal(np.asarray(new.rng_key), np.asarray(state.rng_key))


def test_default_adapt_state_size_is_twice_latent_size():
    kernel, state = make()
    new = kernel.sample(state, (), {})
    # latent size 2, so N = 2 * 2 = 4
    assert new.adapt_state.zs.shape == (4, 2)
    assert new.adapt_state.pes.shape == (4,)


def test_explicit_adapt_state_size():
    kernel, state = make(adapt_state_size=7)
    new = kernel.sample(state, (), {})
    # N = 7 points of latent size 2
    assert new.adapt_state.zs.shape == (7, 2)
    assert new.adapt_state.pes.shape == (7,)


@pytest.mark.parametrize("dense_mass", [True, False])
def test_potential_energies_match_points(dense_mass):
    kernel, state = make(adapt_state_size=6, dense_mass=dense_mass)
    for s in trajectory(kernel, state, 50)[1:]:
        np.testing.assert_allclose(
            float(s.potential_energy), expected_potential(s.z), rtol=1e-8, atol=1e-10
        )
        expected = [expected_potential(z) for z in np.asarray(s.adapt_state.zs)]
        np.testing.assert_allclose(
            np.asarray(s.adapt_state.pes), expected, rtol=1e-8, atol=1e-10
        )


def test_returned_sample_belongs_to_adapt_set():
    kernel, state = make(adapt_state_size=6)
    for s in trajectory(kernel, state, 50)[1:]:
        assert contains(np.asarray(s.adapt_state.zs), np.asarray(s.z))


def test_at_most_one_point_replaced_per_step():
    kernel, state = make(adapt_state_size=6)
    states = trajectory(kernel, state, 200)
    changes = []
    for old, new in zip(states[:-1], states[1:]):
        old_zs = np.asarray(old.adapt_state.zs)
        new_zs = np.asarray(new.adapt_state.zs)
        added = sum(not contains(old_zs, z) for z in new_zs)
        removed = sum(not contains(new_zs, z) for z in old_zs)
        # one proposal per step: it replaces one point (1) or is rejected (0)
        assert added <= 1
        assert removed == added
        changes.append(added)
    assert sum(changes) > 0


def test_accept_probabilities_are_probabilities():
    kernel, state = make(adapt_state_size=6)
    for s in trajectory(kernel, state, 100)[1:]:
        assert 0.0 <= float(s.accept_prob) <= 1.0 + 1e-12
        assert 0.0 <= float(s.mean_accept_prob) <= 1.0 + 1e-12


@pytest.mark.parametrize("dense_mass", [True, False])
def test_proposal_moments_follow_adapt_set(dense_mass):
    kernel, state = make(adapt_state_size=8, dense_mass=dense_mass)
    for s in trajectory(kernel, state, 30)[1:]:
        zs = np.asarray(s.adapt_state.zs)
        # loc = sum of the N points / N
        np.testing.assert_allclose(
            np.asarray(s.adapt_state.loc), zs.sum(0) / 8, rtol=1e-6, atol=1e-8
        )
        scale = np.asarray(s.adapt_state.inv_mass_matrix_sqrt)
        cov = np.cov(zs, rowvar=False)
        # compare shapes only: divide by the trace to remove the N vs N-1 factor
        if dense_mass:
            assert scale.shape == (2, 2)
            got = scale @ scale.T
            np.testing.assert_allclose(
                got / np.trace(got), cov / np.trace(cov), rtol=1e-3, atol=1e-4
            )
        else:
            assert scale.shape == (2,)
            got = scale**2
            var = np.diag(cov)
            np.testing.assert_allclose(
                got / got.sum(), var / var.sum(), rtol=1e-3, atol=1e-4
            )


def test_one_potential_evaluation_per_step():
    calls = []

    def counted(z):
        calls.append(1)
        return 0.5 * jnp.sum(z**2)

    kernel = SA(potential_fn=counted)
    state = kernel.init(
        random.PRNGKey(0), 10, init_params=jnp.zeros(3), model_args=(), model_kwargs={}
    )
    with jax.disable_jit():
        calls.clear()
        kernel.sample(state, (), {})
    # documented: one point evaluated per MCMC step
    assert len(calls) == 1


def test_pytree_parameters_are_preserved():
    def pot(z):
        return 0.5 * z["a"] ** 2 + 0.5 * jnp.sum(z["b"] ** 2)

    kernel = SA(potential_fn=pot)
    init = {"a": jnp.array(0.5), "b": jnp.array([0.1, -0.1])}
    state = kernel.init(
        random.PRNGKey(1), 10, init_params=init, model_args=(), model_kwargs={}
    )
    new = kernel.sample(state, (), {})
    assert set(new.z) == {"a", "b"}
    assert new.z["a"].shape == ()
    assert new.z["b"].shape == (2,)
    # U = 0.5 * a^2 + 0.5 * (b0^2 + b1^2)
    expected = 0.5 * float(new.z["a"]) ** 2 + 0.5 * float(np.sum(np.asarray(new.z["b"]) ** 2))
    np.testing.assert_allclose(float(new.potential_energy), expected, rtol=1e-8)


@pytest.mark.parametrize("dense_mass", [True, False])
def test_samples_target_gaussian(dense_mass):
    kernel, state = make(num_warmup=5000, adapt_state_size=10, dense_mass=dense_mass)

    def step(s, _):
        s = kernel.sample(s, (), {})
        return s, s.z

    _, zs = jax.lax.scan(step, state, None, length=85000)
    zs = np.asarray(zs)[5000:]
    # target mean is MEAN = (1, -2)
    np.testing.assert_allclose(zs.mean(0), MEAN, atol=0.15)
    # target covariance is COV = [[1, 1.2], [1.2, 4]]
    got = np.cov(zs, rowvar=False)
    np.testing.assert_allclose(np.diag(got), [1.0, 4.0], rtol=0.15)
    np.testing.assert_allclose(got[0, 1], 1.2, atol=0.3)


def test_model_arguments_are_used():
    def model(y, scale=1.0):
        mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
        numpyro.sample("y", dist.Normal(mu, scale), obs=y)

    y = jnp.array([1.0, 2.0, 3.0, 2.0])
    kwargs = {"scale": 1.0}
    kernel = SA(model=model, adapt_state_size=6)
    state = kernel.init(
        random.PRNGKey(2), 2000, init_params=None, model_args=(y,), model_kwargs=kwargs
    )

    def step(s, _):
        s = kernel.sample(s, (y,), kwargs)
        return s, (s.z["mu"], s.potential_energy)

    _, (mu, pe) = jax.lax.scan(step, state, None, length=42000)
    mu, pe = np.asarray(mu)[2000:], np.asarray(pe)[2000:]
    # U = -log N(mu;0,1) - sum log N(y_i;mu,1)
    #   = 0.5*mu^2 + 0.5*sum((y_i-mu)^2) + 5*0.5*log(2*pi)
    expected_pe = (
        0.5 * mu[-1] ** 2
        + 0.5 * np.sum((np.array([1.0, 2.0, 3.0, 2.0]) - mu[-1]) ** 2)
        + 2.5 * np.log(2 * np.pi)
    )
    np.testing.assert_allclose(pe[-1], expected_pe, rtol=1e-8)
    # posterior precision = 1 + 4 = 5; mean = (1+2+3+2)/5 = 1.6
    np.testing.assert_allclose(mu.mean(), 1.6, atol=0.07)
    # posterior variance = 1/5 = 0.2
    np.testing.assert_allclose(mu.var(), 0.2, rtol=0.2)


# NOT SETTLED: the proposal covariance normalisation is unstated; should the N adaptation points be normalised by N or N-1?
# NOT SETTLED: the returned SAState's diagnostics are not defined here; is mean_accept_prob averaged over all iterations or restarted after warmup?
