import jax
import jax.numpy as jnp
import numpy as np
import pytest

import numpyro
import numpyro.distributions as dist
from numpyro.handlers import seed
from numpyro.infer.elbo import get_importance_trace_enum

LOG_2PI = np.log(2 * np.pi)


def normal_logpdf(x, loc, scale):
    # -0.5*((x-loc)/scale)^2 - log(scale) - 0.5*log(2*pi)
    return -0.5 * ((x - loc) / scale) ** 2 - np.log(scale) - 0.5 * LOG_2PI


def to_array(value, order=()):
    """Read a log density stored as an array or a funsor, with axes in `order`."""
    if hasattr(value, "inputs"):
        names = list(value.inputs)
        data = np.asarray(value.data)
        assert set(order) <= set(names)
        rest = [n for n in names if n not in order]
        data = np.transpose(data, [names.index(n) for n in list(order) + rest])
        return np.squeeze(data)
    return np.squeeze(np.asarray(value))


def run(model, guide, params, max_plate_nesting, model_deps, guide_desc):
    return get_importance_trace_enum(
        seed(model, jax.random.PRNGKey(0)),
        seed(guide, jax.random.PRNGKey(1)),
        (),
        {},
        params,
        max_plate_nesting,
        model_deps,
        guide_desc,
    )


def continuous_case():
    def model():
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        numpyro.sample("x", dist.Normal(z, 1.0), obs=0.5)

    def guide():
        loc = numpyro.param("loc", 0.0)
        scale = numpyro.param("scale", 1.0, constraint=dist.constraints.positive)
        numpyro.sample("z", dist.Normal(loc, scale))

    return run(
        model,
        guide,
        {"loc": jnp.array(0.3), "scale": jnp.array(2.0)},
        0,
        {"z": frozenset(), "x": frozenset({"z"})},
        {"z": frozenset({"z"})},
    )


def model_enum_case():
    def model():
        z = numpyro.sample(
            "z",
            dist.Categorical(jnp.array([0.2, 0.3, 0.5])),
            infer={"enumerate": "parallel"},
        )
        locs = jnp.array([-1.0, 0.0, 2.0])
        numpyro.sample("x", dist.Normal(locs[z], 1.0), obs=0.5)

    def guide():
        pass

    return run(
        model, guide, {}, 0, {"z": frozenset(), "x": frozenset({"z"})}, {}
    )


def guide_enum_case():
    def model():
        z = numpyro.sample("z", dist.Categorical(jnp.array([0.25, 0.75])))
        locs = jnp.array([-1.0, 1.0])
        numpyro.sample("x", dist.Normal(locs[z], 1.0), obs=0.2)

    def guide():
        q = numpyro.param(
            "q", jnp.array([0.5, 0.5]), constraint=dist.constraints.simplex
        )
        numpyro.sample("z", dist.Categorical(q), infer={"enumerate": "parallel"})

    return run(
        model,
        guide,
        {"q": jnp.array([0.6, 0.4])},
        0,
        {"z": frozenset(), "x": frozenset({"z"})},
        {"z": frozenset({"z"})},
    )


def test_returns_two_traces_and_a_frozenset_of_names():
    result = continuous_case()
    assert isinstance(result, tuple)
    assert len(result) == 3
    model_trace, guide_trace, names = result
    assert {"z", "x"} <= set(model_trace)
    assert "z" in guide_trace
    assert "x" not in guide_trace
    assert isinstance(names, frozenset)
    assert all(isinstance(n, str) for n in names)


def test_model_is_run_against_guide_sample():
    model_trace, guide_trace, _ = continuous_case()
    # the model's z is the value drawn in the guide
    np.testing.assert_allclose(
        to_array(model_trace["z"]["value"]), to_array(guide_trace["z"]["value"])
    )
    # x is observed at 0.5
    np.testing.assert_allclose(to_array(model_trace["x"]["value"]), 0.5)


def test_continuous_log_probs():
    model_trace, guide_trace, _ = continuous_case()
    z = float(to_array(guide_trace["z"]["value"]))
    # guide: log N(z; loc=0.3, scale=2.0), using the supplied params
    np.testing.assert_allclose(
        to_array(guide_trace["z"]["log_prob"]),
        normal_logpdf(z, 0.3, 2.0),
        rtol=1e-5,
    )
    # model prior: log N(z; 0, 1)
    np.testing.assert_allclose(
        to_array(model_trace["z"]["log_prob"]),
        normal_logpdf(z, 0.0, 1.0),
        rtol=1e-5,
    )
    # likelihood: log N(0.5; z, 1)
    np.testing.assert_allclose(
        to_array(model_trace["x"]["log_prob"]),
        normal_logpdf(0.5, z, 1.0),
        rtol=1e-5,
    )


def test_guide_latent_has_log_measure():
    _, guide_trace, _ = continuous_case()
    assert "log_measure" in guide_trace["z"]


def test_model_side_enumeration_log_probs():
    model_trace, _, _ = model_enum_case()
    # log p(z=k) for k = 0, 1, 2: log 0.2, log 0.3, log 0.5
    np.testing.assert_allclose(
        to_array(model_trace["z"]["log_prob"], ("z",)),
        np.log([0.2, 0.3, 0.5]),
        rtol=1e-5,
    )
    # log N(0.5; loc_k, 1) for loc = -1, 0, 2; squared residuals 2.25, 0.25, 2.25
    expected = -0.5 * np.array([2.25, 0.25, 2.25]) - 0.5 * LOG_2PI
    np.testing.assert_allclose(
        to_array(model_trace["x"]["log_prob"], ("z",)), expected, rtol=1e-5
    )


def test_guide_side_enumeration_log_probs():
    model_trace, guide_trace, _ = guide_enum_case()
    # guide: log q = log 0.6, log 0.4 (supplied params, not the 0.5 initial value)
    np.testing.assert_allclose(
        to_array(guide_trace["z"]["log_prob"], ("z",)),
        np.log([0.6, 0.4]),
        rtol=1e-5,
    )
    # model prior: log 0.25, log 0.75
    np.testing.assert_allclose(
        to_array(model_trace["z"]["log_prob"], ("z",)),
        np.log([0.25, 0.75]),
        rtol=1e-5,
    )
    # log N(0.2; -1, 1) and log N(0.2; 1, 1); squared residuals 1.44, 0.64
    expected = -0.5 * np.array([1.44, 0.64]) - 0.5 * LOG_2PI
    np.testing.assert_allclose(
        to_array(model_trace["x"]["log_prob"], ("z",)), expected, rtol=1e-5
    )
    assert "log_measure" in guide_trace["z"]


def test_enumeration_inside_plate():
    data = jnp.array([-0.5, 0.0, 1.5])

    def model():
        with numpyro.plate("i", 3):
            z = numpyro.sample(
                "z",
                dist.Categorical(jnp.array([0.3, 0.7])),
                infer={"enumerate": "parallel"},
            )
            locs = jnp.array([0.0, 1.0])
            numpyro.sample("x", dist.Normal(locs[z], 1.0), obs=data)

    def guide():
        pass

    model_trace, _, _ = run(
        model, guide, {}, 1, {"z": frozenset(), "x": frozenset({"z"})}, {}
    )
    # prior is the same for every plate element: log 0.3, log 0.7
    z_lp = to_array(model_trace["z"]["log_prob"], ("z",))
    z_lp = z_lp.reshape(2, -1)
    np.testing.assert_allclose(
        z_lp,
        np.broadcast_to(np.log([0.3, 0.7])[:, None], z_lp.shape),
        rtol=1e-5,
    )
    # squared residuals (data - loc)^2
    # loc 0: 0.25, 0.0, 2.25
    # loc 1: 2.25, 1.0, 0.25
    sq = np.array([[0.25, 0.0, 2.25], [2.25, 1.0, 0.25]])
    np.testing.assert_allclose(
        to_array(model_trace["x"]["log_prob"], ("z", "i")),
        -0.5 * sq - 0.5 * LOG_2PI,
        rtol=1e-5,
    )


def test_model_params_are_substituted():
    def model():
        mu = numpyro.param("mu", 0.0)
        numpyro.sample("x", dist.Normal(mu, 1.0), obs=1.0)

    def guide():
        pass

    model_trace, _, _ = run(
        model, guide, {"mu": jnp.array(3.0)}, 0, {"x": frozenset()}, {}
    )
    # log N(1; 3, 1) = -0.5*(1-3)^2 - 0.5*log(2*pi) = -2 - 0.5*log(2*pi)
    np.testing.assert_allclose(
        to_array(model_trace["x"]["log_prob"]), -2.0 - 0.5 * LOG_2PI, rtol=1e-5
    )


# LOOKS WRONG: the documentation says the function returns the guide and model traces, but the signature returns a third frozenset[str]; I would expect the docstring to say which site names it holds, since callers cannot otherwise check it.

# NOT SETTLED: the value of "log_measure"; should it equal the site's log_prob, a zero (counting measure) term or something else, and which sites count as "measure vars"?
# NOT SETTLED: under handlers.scale or plate subsampling, should the stored "log_prob" include the scale factor or be the unscaled density?
