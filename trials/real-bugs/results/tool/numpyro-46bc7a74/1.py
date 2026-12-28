import jax
import jax.numpy as jnp
import numpy as np
import pytest

from numpyro.infer.sa import SA

MU = np.array([1.0, -2.0])
SD = np.array([0.5, 2.0])
RHO = 0.9
COV = np.array([[1.0, RHO], [RHO, 1.0]])
PREC = np.linalg.inv(COV)


def diag_potential(x):
    return 0.5 * jnp.sum(((x - MU) / SD) ** 2)


def corr_potential(x):
    return 0.5 * x @ jnp.asarray(PREC, dtype=x.dtype) @ x


def make(potential_fn, dim=2, num_warmup=100, seed=0, **kwargs):
    kernel = SA(potential_fn=potential_fn, **kwargs)
    state = kernel.init(
        jax.random.PRNGKey(seed), num_warmup, init_params=jnp.zeros(dim)
    )
    return kernel, state


def run(kernel, state, n, model_args=()):
    def body(s, _):
        s = kernel.sample(s, model_args, {})
        return s, s

    return jax.jit(lambda s: jax.lax.scan(body, s, None, length=n))(state)


def rows_in(rows, pool):
    """For each row, whether it appears in pool."""
    rows, pool = np.asarray(rows), np.asarray(pool)
    return np.array(
        [np.any(np.all(np.isclose(pool, r, rtol=0, atol=1e-6), axis=1)) for r in rows]
    )


def test_step_advances_counter_and_key_and_keeps_structure():
    kernel, state = make(diag_potential)
    new = kernel.sample(state, (), {})
    assert type(new) is type(state)
    assert int(new.i) == int(state.i) + 1  # one MCMC step
    assert new.z.shape == (2,)  # same shape as init_params
    assert not np.array_equal(np.asarray(new.rng_key), np.asarray(state.rng_key))


def test_same_state_gives_same_result():
    kernel, state = make(diag_potential)
    a = kernel.sample(state, (), {})
    b = kernel.sample(state, (), {})
    np.testing.assert_array_equal(np.asarray(a.z), np.asarray(b.z))
    np.testing.assert_array_equal(
        np.asarray(a.adapt_state.zs), np.asarray(b.adapt_state.zs)
    )


@pytest.mark.parametrize("dim", [1, 3, 5])
def test_default_adapt_state_size_is_twice_latent_size(dim):
    kernel, state = make(lambda x: 0.5 * jnp.sum(x**2), dim=dim)
    new = kernel.sample(state, (), {})
    assert new.adapt_state.zs.shape == (2 * dim, dim)  # N = 2 * latent size
    assert new.adapt_state.pes.shape == (2 * dim,)


@pytest.mark.parametrize("dense_mass", [True, False])
def test_stored_energies_match_points_and_z_is_from_the_set(dense_mass):
    kernel, state = make(diag_potential, adapt_state_size=8, dense_mass=dense_mass)
    _, states = run(kernel, state, 200)
    zs = np.asarray(states.adapt_state.zs)  # (200, 8, 2)
    z = np.asarray(states.z)
    # U(x) = 0.5 * sum(((x - mu) / sd)^2)
    np.testing.assert_allclose(
        np.asarray(states.adapt_state.pes),
        0.5 * np.sum(((zs - MU) / SD) ** 2, axis=-1),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(states.potential_energy),
        0.5 * np.sum(((z - MU) / SD) ** 2, axis=-1),
        rtol=1e-4,
        atol=1e-4,
    )
    for t in range(200):
        assert rows_in(z[t : t + 1], zs[t])[0]


def test_each_step_evaluates_once_and_substitutes_at_most_the_proposal():
    calls = []

    def potential(x):
        jax.debug.callback(lambda v: calls.append(np.array(v)), x)
        return 0.5 * jnp.sum(x**2)

    kernel, state = make(potential, adapt_state_size=6)
    jax.effects_barrier()
    for _ in range(30):
        calls.clear()
        new = kernel.sample(state, (), {})
        jax.block_until_ready(new)
        jax.effects_barrier()
        assert len(calls) == 1  # one potential evaluation per step
        old_zs = np.asarray(state.adapt_state.zs)
        new_zs = np.asarray(new.adapt_state.zs)
        # at least N - 1 = 6 - 1 = 5 old points survive
        assert rows_in(old_zs, new_zs).sum() >= 5
        # every new point is either an old one or the proposal
        assert rows_in(new_zs, np.vstack([old_zs, calls[0][None]])).all()
        state = new


@pytest.mark.parametrize("dense_mass", [True, False])
def test_proposal_uses_mean_and_covariance_of_the_set(dense_mass):
    calls = []

    def potential(x):
        jax.debug.callback(lambda v: calls.append(np.array(v)), x)
        return corr_potential(x)

    kernel, state = make(potential, adapt_state_size=20, dense_mass=dense_mass)
    state, _ = run(kernel, state, 1000)
    jax.effects_barrier()
    calls.clear()
    keys = jax.random.split(jax.random.PRNGKey(7), 4000)
    out = jax.lax.map(
        lambda k: kernel.sample(state._replace(rng_key=k), (), {}).z, keys
    )
    jax.block_until_ready(out)
    jax.effects_barrier()
    props = np.stack(calls)
    assert props.shape == (4000, 2)

    zs = np.asarray(state.adapt_state.zs)
    mean = zs.mean(0)  # sum of the 20 points / 20
    cov = np.cov(zs, rowvar=False, bias=True)  # divisor 20 (19 is within tolerance)
    if not dense_mass:
        cov = np.diag(np.diag(cov))  # diagonal: off-diagonal terms are 0
    sd = np.sqrt(np.diag(cov))
    np.testing.assert_allclose((props.mean(0) - mean) / sd, 0.0, atol=0.08)
    np.testing.assert_allclose(
        np.cov(props, rowvar=False) / np.outer(sd, sd),
        cov / np.outer(sd, sd),
        atol=0.15,
    )


def test_accept_prob_is_a_probability_and_flat_steps_do_not_diverge():
    kernel, state = make(lambda x: 0.0 * jnp.sum(x), adapt_state_size=8)
    _, states = run(kernel, state, 100)
    p = np.asarray(states.accept_prob)
    assert np.all((p >= -1e-6) & (p <= 1 + 1e-6))  # probability lies in [0, 1]
    assert not np.any(np.asarray(states.diverging))  # energy difference is 0 - 0 = 0


def test_mean_accept_prob_is_running_mean_in_each_phase():
    kernel, state = make(diag_potential, num_warmup=5, adapt_state_size=8)
    _, states = run(kernel, state, 12)
    p = np.asarray(states.accept_prob)
    expected = np.concatenate(
        [
            np.cumsum(p[:5]) / np.arange(1, 6),  # warmup: (p1+..+pk)/k, k=1..5
            np.cumsum(p[5:]) / np.arange(1, 8),  # sampling: (p6+..+p_{5+k})/k, k=1..7
        ]
    )
    np.testing.assert_allclose(
        np.asarray(states.mean_accept_prob), expected, rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("dense_mass", [True, False])
def test_samples_recover_gaussian_moments(dense_mass):
    kernel, state = make(
        diag_potential,
        num_warmup=5000,
        adapt_state_size=20,
        dense_mass=dense_mass,
    )
    state, _ = run(kernel, state, 5000)
    _, states = run(kernel, state, 80000)
    z = np.asarray(states.z)
    # target mean = (1, -2), error measured in units of sd = (0.5, 2)
    np.testing.assert_allclose((z.mean(0) - MU) / SD, 0.0, atol=0.12)
    # target variance = (0.5^2, 2^2) = (0.25, 4)
    np.testing.assert_allclose(z.var(0), [0.25, 4.0], rtol=0.15)


def test_dense_mass_recovers_correlation():
    kernel, state = make(corr_potential, num_warmup=5000, adapt_state_size=20)
    state, _ = run(kernel, state, 5000)
    _, states = run(kernel, state, 80000)
    z = np.asarray(states.z)
    assert np.corrcoef(z.T)[0, 1] == pytest.approx(0.9, abs=0.04)  # rho = 0.9
    np.testing.assert_allclose(z.var(0), [1.0, 1.0], rtol=0.15)  # diag(COV)


def test_zero_density_region_is_never_sampled():
    def potential(x):
        return jnp.where(jnp.all(jnp.abs(x) < 10.0), 0.0, jnp.inf)

    kernel, state = make(potential, dim=1, num_warmup=3000, adapt_state_size=10)
    state, _ = run(kernel, state, 3000)
    _, states = run(kernel, state, 60000)
    z = np.asarray(states.z)
    assert np.all(np.abs(z) < 10.0)
    # Uniform(-10, 10): variance = 20^2 / 12 = 33.33
    assert z.var() == pytest.approx(400.0 / 12.0, rel=0.15)


def test_dict_params_keep_their_structure():
    def potential(p):
        return 0.5 * (p["a"] ** 2 + jnp.sum(p["b"] ** 2))

    kernel = SA(potential_fn=potential)
    init = {"a": jnp.array(0.0), "b": jnp.zeros(2)}
    state = kernel.init(jax.random.PRNGKey(0), 10, init_params=init)
    new = kernel.sample(state, (), {})
    assert set(new.z) == {"a", "b"}
    assert new.z["a"].shape == ()
    assert new.z["b"].shape == (2,)
    assert new.adapt_state.zs.shape == (6, 3)  # latent size 1 + 2 = 3, N = 2 * 3
    # U = 0.5 * (a^2 + b0^2 + b1^2)
    expected = 0.5 * (float(new.z["a"]) ** 2 + float(np.sum(np.asarray(new.z["b"]) ** 2)))
    assert float(new.potential_energy) == pytest.approx(expected, rel=1e-4, abs=1e-5)


def test_model_args_are_passed_to_the_model():
    import numpyro
    import numpyro.distributions as dist

    def model(loc, scale=1.0):
        numpyro.sample("x", dist.Normal(loc, scale))

    kernel = SA(model=model, adapt_state_size=10)
    args, kwargs = (3.0,), {"scale": 2.0}
    state = kernel.init(
        jax.random.PRNGKey(0), 100, model_args=args, model_kwargs=kwargs
    )
    new = kernel.sample(state, args, kwargs)
    x = float(new.z["x"])
    # -log N(x | 3, 2) = 0.5*((x-3)/2)^2 + log(2) + 0.5*log(2*pi)
    expected = 0.5 * ((x - 3.0) / 2.0) ** 2 + np.log(2.0) + 0.5 * np.log(2 * np.pi)
    assert float(new.potential_energy) == pytest.approx(expected, rel=1e-4)


# NOT SETTLED: the acceptance probability of the proposal is named but has no formula here, so only its range and running mean are tested; which expression should `accept_prob` equal?
# NOT SETTLED: no threshold or reference energy for `diverging` is given; how large an energy increase, measured from which state, should set it to True?
