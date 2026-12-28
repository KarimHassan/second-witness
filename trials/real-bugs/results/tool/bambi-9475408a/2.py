import warnings

import numpy as np
import pandas as pd
import pytest

import bambi as bmb
from bambi import Formula, Prior
from bambi.models import Model


def make_data():
    rng = np.random.default_rng(1234)
    n = 40
    return pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "g": np.repeat(["a", "b", "c", "d"], n // 4),
        }
    )


def make_model():
    return Model("y ~ x1 + x2 + (x1|g)", make_data())


def make_distributional_model():
    formula = Formula("y ~ x1 + (1|g)", "sigma ~ x1 + (1|g)")
    return Model(formula, make_data())


def get_prior(model, term, component="mu"):
    return model.components[component].terms[term].prior


def normal(mu, sigma):
    return Prior("Normal", mu=mu, sigma=sigma)


def hierarchical(scale):
    return Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=scale))


def assert_normal(prior, mu, sigma):
    assert prior.name == "Normal"
    np.testing.assert_allclose(prior.args["mu"], mu)
    np.testing.assert_allclose(prior.args["sigma"], sigma)


def assert_hierarchical(prior, scale):
    assert prior.name == "Normal"
    assert prior.args["sigma"].name == "HalfNormal"
    np.testing.assert_allclose(prior.args["sigma"].args["sigma"], scale)


def snapshot(model, term, component="mu"):
    return str(get_prior(model, term, component))


def test_priors_dict_updates_only_named_term():
    model = make_model()
    others = ["Intercept", "x2", "1|g", "x1|g"]
    before = {name: snapshot(model, name) for name in others}
    model.set_priors(priors={"x1": normal(3, 7)})
    # supplied values are retained: mu=3, sigma=7
    assert_normal(get_prior(model, "x1"), 3, 7)
    assert {name: snapshot(model, name) for name in others} == before


def test_successive_calls_keep_earlier_updates():
    model = make_model()
    model.set_priors(priors={"x1": normal(1, 2)})
    model.set_priors(priors={"x2": normal(3, 4)})
    assert_normal(get_prior(model, "x1"), 1, 2)  # from first call
    assert_normal(get_prior(model, "x2"), 3, 4)  # from second call


def test_no_arguments_changes_nothing():
    model = make_model()
    names = ["Intercept", "x1", "x2", "1|g", "x1|g"]
    before = {name: snapshot(model, name) for name in names}
    model.set_priors()
    assert {name: snapshot(model, name) for name in names} == before


def test_common_applies_to_common_terms_excluding_intercept():
    model = make_model()
    others = ["Intercept", "1|g", "x1|g"]
    before = {name: snapshot(model, name) for name in others}
    model.set_priors(common=normal(2, 9))
    assert_normal(get_prior(model, "x1"), 2, 9)  # common slope
    assert_normal(get_prior(model, "x2"), 2, 9)  # common slope
    assert {name: snapshot(model, name) for name in others} == before


def test_group_specific_applies_to_all_group_specific_terms():
    model = make_model()
    others = ["Intercept", "x1", "x2"]
    before = {name: snapshot(model, name) for name in others}
    model.set_priors(group_specific=hierarchical(6))
    assert_hierarchical(get_prior(model, "1|g"), 6)  # HalfNormal scale = 6
    assert_hierarchical(get_prior(model, "x1|g"), 6)  # HalfNormal scale = 6
    assert {name: snapshot(model, name) for name in others} == before


def test_intercept_prior_set_through_priors():
    model = make_model()
    model.set_priors(priors={"Intercept": normal(5, 2)})
    assert_normal(get_prior(model, "Intercept"), 5, 2)  # supplied mu=5, sigma=2


def test_priors_entry_takes_precedence_over_common():
    model = make_model()
    model.set_priors(priors={"x1": normal(1, 2)}, common=normal(3, 4))
    assert_normal(get_prior(model, "x1"), 1, 2)  # priors wins
    assert_normal(get_prior(model, "x2"), 3, 4)  # falls back to common


def test_priors_entry_takes_precedence_over_group_specific():
    model = make_model()
    model.set_priors(priors={"1|g": hierarchical(2)}, group_specific=hierarchical(8))
    assert_hierarchical(get_prior(model, "1|g"), 2)  # priors wins
    assert_hierarchical(get_prior(model, "x1|g"), 8)  # falls back to group_specific


def test_priors_common_and_group_specific_keys():
    model = make_model()
    intercept_before = snapshot(model, "Intercept")
    model.set_priors(priors={"common": normal(1, 3), "group_specific": hierarchical(4)})
    assert_normal(get_prior(model, "x1"), 1, 3)
    assert_normal(get_prior(model, "x2"), 1, 3)
    assert_hierarchical(get_prior(model, "1|g"), 4)
    assert_hierarchical(get_prior(model, "x1|g"), 4)
    assert snapshot(model, "Intercept") == intercept_before


def test_constant_component_prior():
    model = make_model()
    model.set_priors(priors={"sigma": Prior("HalfNormal", sigma=11)})
    prior = model.components["sigma"].prior
    assert prior.name == "HalfNormal"
    np.testing.assert_allclose(prior.args["sigma"], 11)  # supplied sigma=11


def test_nested_parent_prior_takes_precedence_over_bare_term():
    model = make_model()
    model.set_priors(priors={"x1": normal(1, 2), "mu": {"x1": normal(3, 4)}})
    assert_normal(get_prior(model, "x1"), 3, 4)  # nested wins


def test_nested_prior_for_modeled_parameter():
    model = make_distributional_model()
    parent_before = snapshot(model, "x1")
    model.set_priors(priors={"sigma": {"x1": normal(0, 0.25)}})
    assert_normal(get_prior(model, "x1", "sigma"), 0, 0.25)
    assert snapshot(model, "x1") == parent_before


def test_common_argument_only_affects_parent_parameter():
    model = make_distributional_model()
    sigma_before = snapshot(model, "x1", "sigma")
    model.set_priors(common=normal(2, 5))
    assert_normal(get_prior(model, "x1"), 2, 5)
    assert snapshot(model, "x1", "sigma") == sigma_before


def test_group_specific_argument_affects_every_parameter():
    model = make_distributional_model()
    model.set_priors(group_specific=hierarchical(3))
    assert_hierarchical(get_prior(model, "1|g"), 3)
    assert_hierarchical(get_prior(model, "1|g", "sigma"), 3)


def test_unknown_name_warns_by_default():
    model = make_model()
    with pytest.warns(Warning):
        model.set_priors(priors={"not_a_term": normal(0, 1)})


def test_unknown_name_raises_when_configured():
    model = make_model()
    previous = bmb.config["UNUSED_PRIORS"]
    bmb.config["UNUSED_PRIORS"] = "error"
    try:
        with pytest.raises(Exception):
            model.set_priors(priors={"not_a_term": normal(0, 1)})
    finally:
        bmb.config["UNUSED_PRIORS"] = previous


def test_unknown_name_silent_when_ignored():
    model = make_model()
    previous = bmb.config["UNUSED_PRIORS"]
    bmb.config["UNUSED_PRIORS"] = "ignore"
    try:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            model.set_priors(priors={"not_a_term": normal(0, 1)})
    finally:
        bmb.config["UNUSED_PRIORS"] = previous
    assert not [w for w in record if "not_a_term" in str(w.message)]


# NOT SETTLED: `common` and `group_specific` accept an int or float, but should that number be read as a scale, a scaling factor for the automatic prior, or a fixed value?
