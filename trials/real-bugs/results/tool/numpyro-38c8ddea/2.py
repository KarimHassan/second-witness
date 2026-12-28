import jax.numpy as jnp
import numpy as np

import numpyro
import numpyro.distributions as dist
from numpyro.infer.elbo import get_importance_trace_enum

ENUM = {"enumerate": "parallel"}
HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)


def run(model, guide, names, params=None, max_plate_nesting=0, args=(), kwargs=None):
    result = get_importance_trace_enum(
        model,
        guide,
        args,
        {} if kwargs is None else kwargs,
        {} if params is None else params,
        max_plate_nesting,
        {name: frozenset() for name in names},
        {name: frozenset({name}) for name in names},
    )
    assert len(result) == 3
    first, second, third = result
    # The observed site "x" exists only in the model, which identifies each trace.
    model_tr, guide_tr = (first, second) if "x" in first else (second, first)
    assert "x" in model_tr
    assert "x" not in guide_tr
    return model_tr, guide_tr, third


def values(x, order=()):
    data = np.asarray(getattr(x, "data", x))
    if order:
        inputs = list(x.inputs)
        assert sorted(inputs) == sorted(order)
        data = np.transpose(data, [inputs.index(name) for name in order])
    return data


def bern_model(x=0.0):
    z = numpyro.sample("z", dist.Bernoulli(0.6))
    loc = jnp.array([-1.0, 2.0])[z.astype(jnp.int32)]
    numpyro.sample("x", dist.Normal(loc, 1.0), obs=x)


def bern_guide(x=0.0):
    numpyro.sample("z", dist.Bernoulli(0.3), infer=ENUM)


def test_returns_two_traces_and_a_frozenset_of_names():
    model_tr, guide_tr, names = run(bern_model, bern_guide, ["z", "x"])
    assert "z" in model_tr
    assert "z" in guide_tr
    assert isinstance(names, frozenset)
    assert all(isinstance(name, str) for name in names)


def test_guide_is_enumerated_over_full_support():
    _, guide_tr, _ = run(bern_model, bern_guide, ["z", "x"])
    # Bernoulli support is {0, 1}
    np.testing.assert_array_equal(values(guide_tr["z"]["value"]).ravel(), [0, 1])


def test_model_is_run_against_enumerated_guide():
    model_tr, _, _ = run(bern_model, bern_guide, ["z", "x"])
    # the model takes the guide's enumerated values {0, 1}
    np.testing.assert_array_equal(values(model_tr["z"]["value"]).ravel(), [0, 1])


def test_guide_log_prob():
    _, guide_tr, _ = run(bern_model, bern_guide, ["z", "x"])
    # q(z=0) = 1 - 0.3 = 0.7, q(z=1) = 0.3
    expected = np.log([0.7, 0.3])
    np.testing.assert_allclose(
        values(guide_tr["z"]["log_prob"]).ravel(), expected, rtol=1e-5
    )


def test_model_latent_log_prob():
    model_tr, _, _ = run(bern_model, bern_guide, ["z", "x"])
    # p(z=0) = 1 - 0.6 = 0.4, p(z=1) = 0.6
    expected = np.log([0.4, 0.6])
    np.testing.assert_allclose(
        values(model_tr["z"]["log_prob"]).ravel(), expected, rtol=1e-5
    )


def test_model_observed_log_prob():
    model_tr, _, _ = run(bern_model, bern_guide, ["z", "x"])
    # x = 0, locs (-1, 2): -0.5 * 1**2 - c, -0.5 * 2**2 - c, c = 0.5 * log(2 pi)
    expected = np.array([-0.5 - HALF_LOG_2PI, -2.0 - HALF_LOG_2PI])
    np.testing.assert_allclose(
        values(model_tr["x"]["log_prob"]).ravel(), expected, rtol=1e-5
    )


def test_log_measure_stored_for_enumerated_guide_variable_only():
    model_tr, guide_tr, _ = run(bern_model, bern_guide, ["z", "x"])
    assert "log_measure" in guide_tr["z"]
    # an observed site is not integrated over, so it is not a measure variable
    assert "log_measure" not in model_tr["x"]


def test_args_are_forwarded():
    model_tr, _, _ = run(bern_model, bern_guide, ["z", "x"], args=(1.0,))
    # x = 1, locs (-1, 2): -0.5 * 2**2 - c, -0.5 * 1**2 - c
    expected = np.array([-2.0 - HALF_LOG_2PI, -0.5 - HALF_LOG_2PI])
    np.testing.assert_allclose(
        values(model_tr["x"]["log_prob"]).ravel(), expected, rtol=1e-5
    )


def test_kwargs_are_forwarded():
    model_tr, _, _ = run(bern_model, bern_guide, ["z", "x"], kwargs={"x": 2.0})
    # x = 2, locs (-1, 2): -0.5 * 3**2 - c, -0.5 * 0**2 - c
    expected = np.array([-4.5 - HALF_LOG_2PI, -HALF_LOG_2PI])
    np.testing.assert_allclose(
        values(model_tr["x"]["log_prob"]).ravel(), expected, rtol=1e-5
    )


def test_params_are_substituted_into_guide_and_model():
    def model():
        p = numpyro.param("p", 0.5)
        z = numpyro.sample("z", dist.Bernoulli(p))
        numpyro.sample("x", dist.Normal(z, 1.0), obs=0.0)

    def guide():
        q = numpyro.param("q", 0.5)
        numpyro.sample("z", dist.Bernoulli(q), infer=ENUM)

    model_tr, guide_tr, _ = run(
        model, guide, ["z", "x"], params={"p": jnp.array(0.9), "q": jnp.array(0.2)}
    )
    # q = 0.2 gives (0.8, 0.2); p = 0.9 gives (0.1, 0.9)
    np.testing.assert_allclose(
        values(guide_tr["z"]["log_prob"]).ravel(), np.log([0.8, 0.2]), rtol=1e-5
    )
    np.testing.assert_allclose(
        values(model_tr["z"]["log_prob"]).ravel(), np.log([0.1, 0.9]), rtol=1e-5
    )


def test_model_side_enumeration():
    def model():
        z = numpyro.sample(
            "z", dist.Categorical(jnp.array([0.2, 0.3, 0.5])), infer=ENUM
        )
        numpyro.sample("x", dist.Normal(z, 1.0), obs=1.0)

    def guide():
        pass

    model_tr, _, _ = run(model, guide, ["z", "x"])
    np.testing.assert_array_equal(values(model_tr["z"]["value"]).ravel(), [0, 1, 2])
    # prior probabilities of the three categories
    np.testing.assert_allclose(
        values(model_tr["z"]["log_prob"]).ravel(), np.log([0.2, 0.3, 0.5]), rtol=1e-5
    )
    # x = 1, locs (0, 1, 2): -0.5 * 1 - c, -0 - c, -0.5 * 1 - c
    expected = np.array([-0.5, 0.0, -0.5]) - HALF_LOG_2PI
    np.testing.assert_allclose(
        values(model_tr["x"]["log_prob"]).ravel(), expected, rtol=1e-5
    )
    assert "log_measure" in model_tr["z"]


def test_enumeration_inside_plate():
    def model():
        with numpyro.plate("i", 2):
            z = numpyro.sample("z", dist.Bernoulli(0.6))
            numpyro.sample("x", dist.Normal(z, 1.0), obs=jnp.array([0.0, 2.0]))

    def guide():
        with numpyro.plate("i", 2):
            numpyro.sample("z", dist.Bernoulli(jnp.array([0.3, 0.8])), infer=ENUM)

    model_tr, guide_tr, _ = run(model, guide, ["z", "x"], max_plate_nesting=1)
    # rows are z = 0, 1; columns are plate index: q = (0.3, 0.8)
    expected_q = np.log([[0.7, 0.2], [0.3, 0.8]])
    np.testing.assert_allclose(
        values(guide_tr["z"]["log_prob"], ("z", "i")), expected_q, rtol=1e-5
    )
    # x = (0, 2), loc = z: z=0 gives -0.5 * (0, 4) - c; z=1 gives -0.5 * (1, 1) - c
    expected_x = np.array([[0.0, -2.0], [-0.5, -0.5]]) - HALF_LOG_2PI
    np.testing.assert_allclose(
        values(model_tr["x"]["log_prob"], ("z", "i")), expected_x, rtol=1e-5
    )


# LOOKS WRONG: the documentation says traces are returned, but the signature returns a third frozenset[str]; I would expect it to be described, because callers cannot otherwise know which names it holds.
# LOOKS WRONG: the summary names the guide trace before the model trace, while the arguments are model first and the return type does not say which is which; I would expect the return order to be stated, because swapping two TraceT values passes type checks.
# NOT SETTLED: the contents of the third return value; does it hold the model-only enumerated variables, all enumerated variables, or something else, and does it include plate names?
# NOT SETTLED: handling of numpyro.handlers.scale and mask; does the stored log probability include the site's scale, or is it the unscaled distribution log density?
