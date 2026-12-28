import warnings

import numpy as np
import pandas as pd
import pytest

import bambi as bmb
from bambi.models import Model


def make_data():
    rng = np.random.default_rng(1234)
    n = 40
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "g": np.repeat(["a", "b", "c", "d"], n // 4),
        }
    )


def common_model():
    return Model("y ~ x + z", make_data())


def group_model():
    return Model("y ~ x + (1|g) + (0 + x|g)", make_data())


def distributional_model():
    formula = bmb.Formula("y ~ x + (1|g)", "sigma ~ z + (1|g)")
    return Model(formula, make_data())


def term_prior(model, term, component="mu"):
    return model.components[component].terms[term].prior


def normal(sigma, mu=0):
    return bmb.Prior("Normal", mu=mu, sigma=sigma)


def group_prior(scale):
    return bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=scale))


def assert_normal(prior, sigma, mu=0):
    assert prior.name == "Normal"
    np.testing.assert_allclose(prior.args["mu"], mu)
    np.testing.assert_allclose(prior.args["sigma"], sigma)


def assert_group(prior, scale):
    assert prior.name == "Normal"
    assert prior.args["sigma"].name == "HalfNormal"
    np.testing.assert_allclose(prior.args["sigma"].args["sigma"], scale)


def test_priors_updates_named_term_only():
    model = common_model()
    z_before = repr(term_prior(model, "z"))
    intercept_before = repr(term_prior(model, "Intercept"))
    model.set_priors(priors={"x": normal(3.5)})
    assert_normal(term_prior(model, "x"), 3.5)  # supplied value, not rescaled
    assert repr(term_prior(model, "z")) == z_before
    assert repr(term_prior(model, "Intercept")) == intercept_before


def test_successive_calls_keep_earlier_updates():
    model = common_model()
    model.set_priors(priors={"x": normal(3.5)})
    model.set_priors(priors={"z": normal(4.5)})
    assert_normal(term_prior(model, "x"), 3.5)
    assert_normal(term_prior(model, "z"), 4.5)


def test_common_applies_to_all_common_terms_but_not_intercept():
    model = common_model()
    intercept_before = repr(term_prior(model, "Intercept"))
    model.set_priors(common=normal(6))
    assert_normal(term_prior(model, "x"), 6)
    assert_normal(term_prior(model, "z"), 6)
    assert repr(term_prior(model, "Intercept")) == intercept_before


def test_common_does_not_change_group_specific_terms():
    model = group_model()
    before = {name: repr(term_prior(model, name)) for name in ("1|g", "x|g")}
    model.set_priors(common=normal(6))
    assert_normal(term_prior(model, "x"), 6)
    for name, value in before.items():
        assert repr(term_prior(model, name)) == value


def test_common_applies_only_to_parent_parameter():
    model = distributional_model()
    z_before = repr(term_prior(model, "z", "sigma"))
    model.set_priors(common=normal(6))
    assert_normal(term_prior(model, "x"), 6)
    assert repr(term_prior(model, "z", "sigma")) == z_before


def test_intercept_prior_is_set_through_priors():
    model = common_model()
    model.set_priors(priors={"Intercept": normal(8, mu=2)})
    assert_normal(term_prior(model, "Intercept"), 8, mu=2)


def test_group_specific_applies_to_all_group_terms_only():
    model = group_model()
    x_before = repr(term_prior(model, "x"))
    model.set_priors(group_specific=group_prior(7))
    assert_group(term_prior(model, "1|g"), 7)
    assert_group(term_prior(model, "x|g"), 7)
    assert repr(term_prior(model, "x")) == x_before


def test_group_specific_applies_across_components():
    model = distributional_model()
    model.set_priors(group_specific=group_prior(7))
    assert_group(term_prior(model, "1|g", "mu"), 7)
    assert_group(term_prior(model, "1|g", "sigma"), 7)


def test_priors_entry_takes_precedence_over_common():
    model = common_model()
    model.set_priors(priors={"x": normal(2)}, common=normal(9))
    assert_normal(term_prior(model, "x"), 2)  # from priors
    assert_normal(term_prior(model, "z"), 9)  # from common


def test_priors_entry_takes_precedence_over_group_specific():
    model = group_model()
    model.set_priors(priors={"1|g": group_prior(2)}, group_specific=group_prior(9))
    assert_group(term_prior(model, "1|g"), 2)  # from priors
    assert_group(term_prior(model, "x|g"), 9)  # from group_specific


def test_common_key_in_priors_takes_precedence_over_common_argument():
    model = common_model()
    model.set_priors(priors={"common": normal(2)}, common=normal(9))
    assert_normal(term_prior(model, "x"), 2)
    assert_normal(term_prior(model, "z"), 2)


def test_group_key_in_priors_takes_precedence_over_group_argument():
    model = group_model()
    model.set_priors(priors={"group_specific": group_prior(2)}, group_specific=group_prior(9))
    assert_group(term_prior(model, "1|g"), 2)
    assert_group(term_prior(model, "x|g"), 2)


def test_nested_component_priors_update_that_component():
    model = distributional_model()
    model.set_priors(priors={"sigma": {"z": normal(0.25)}})
    assert_normal(term_prior(model, "z", "sigma"), 0.25)


def test_nested_parent_prior_takes_precedence_over_bare_term():
    model = common_model()
    model.set_priors(priors={"x": normal(2), "mu": {"x": normal(5)}})
    assert_normal(term_prior(model, "x"), 5)  # nested wins


def test_bare_and_nested_parent_priors_are_combined():
    model = common_model()
    model.set_priors(priors={"x": normal(2), "mu": {"z": normal(5)}})
    assert_normal(term_prior(model, "x"), 2)
    assert_normal(term_prior(model, "z"), 5)


def test_constant_component_accepts_prior():
    model = common_model()
    model.set_priors(priors={"sigma": bmb.Prior("HalfNormal", sigma=11)})
    prior = model.components["sigma"].prior
    assert prior.name == "HalfNormal"
    np.testing.assert_allclose(prior.args["sigma"], 11)


def test_unknown_name_warns():
    model = common_model()
    with pytest.warns(Warning, match="nonexistent"):
        model.set_priors(priors={"nonexistent": normal(1)})


def test_unknown_name_raises_when_configured():
    model = common_model()
    previous = bmb.config["UNUSED_PRIORS"]
    bmb.config["UNUSED_PRIORS"] = "error"
    try:
        with pytest.raises(Exception, match="nonexistent"):
            model.set_priors(priors={"nonexistent": normal(1)})
    finally:
        bmb.config["UNUSED_PRIORS"] = previous


def test_unknown_name_silent_when_ignored():
    model = common_model()
    previous = bmb.config["UNUSED_PRIORS"]
    bmb.config["UNUSED_PRIORS"] = "ignore"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_priors(priors={"nonexistent": normal(1)})
        assert not any("nonexistent" in str(w.message) for w in caught)
    finally:
        bmb.config["UNUSED_PRIORS"] = previous


def test_updated_prior_is_used_when_sampling_from_prior():
    model = common_model()
    model.set_priors(priors={"x": normal(0.001, mu=50)})
    model.build()
    idata = model.prior_predictive(draws=100, random_seed=1)
    # Normal(50, 0.001): every draw lies within 50 +/- 0.01 (10 standard deviations)
    np.testing.assert_allclose(idata.prior["x"].values, 50, atol=0.01)


# LOOKS WRONG: set_priors says `common` and `group_specific` accept int or float, but `Model` says term priors are `Prior`, `R2D2`, `R2D2M2` or `dict`, so I would expect numbers to be either defined for terms or not accepted.

# NOT SETTLED: a number passed as `common` or `group_specific` could be a scale or a fixed value; which does it mean?
# NOT SETTLED: whether calling set_priors after build() affects the already built model is not stated; is a rebuild automatic, required, or disallowed?
