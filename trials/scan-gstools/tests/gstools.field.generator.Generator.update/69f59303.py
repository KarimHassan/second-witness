import numpy as np
import pytest
from gstools import Gaussian
from gstools.field.generator import Generator, RandMeth

# Generator is abstract, so the documented contract of update() is exercised
# through RandMeth, a concrete subclass of Generator in the same module.
# These results are evidence about RandMeth's update().

POS = np.array(
    [
        [0.0, 1.0, 2.5, 4.0, 7.0, 11.0],
        [0.0, 0.5, 3.0, 1.0, 6.0, 2.0],
    ]
)


def make_model(var=1.5, len_scale=3.0):
    return Gaussian(dim=2, var=var, len_scale=len_scale)


def make_gen(model=None, seed=1234):
    model = make_model() if model is None else model
    return RandMeth(model, mode_no=200, seed=seed)


def field(gen):
    return np.array(gen(POS, add_nugget=False), copy=True)


def test_randmeth_is_a_generator():
    assert isinstance(make_gen(), Generator)


def test_update_without_arguments_changes_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update()
    # no new model and seed=nan, so expected field = field before
    np.testing.assert_array_equal(field(gen), before)
    assert gen.model == make_model()


@pytest.mark.parametrize("nan", [np.nan, float("nan")])
def test_update_nan_seed_keeps_seed(nan):
    gen = make_gen()
    before = field(gen)
    gen.update(seed=nan)
    # actual seed (1234) is kept, so expected field = field before
    np.testing.assert_array_equal(field(gen), before)


def test_update_same_seed_changes_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=1234)
    # 1234 == 1234, not different, so expected field = field before
    np.testing.assert_array_equal(field(gen), before)


def test_update_equal_model_changes_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update(model=make_model())
    # var 1.5 == 1.5 and len_scale 3 == 3, so expected field = field before
    np.testing.assert_array_equal(field(gen), before)


def test_update_new_seed():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=98765)
    # expected = generator built directly with the same model and seed 98765
    expected = field(make_gen(seed=98765))
    np.testing.assert_allclose(field(gen), expected)
    assert not np.allclose(field(gen), before)
    assert gen.model == make_model()


def test_update_back_to_old_seed_restores_field():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=98765)
    gen.update(seed=1234)
    # seed sequence 1234 -> 98765 -> 1234, so expected = initial field
    np.testing.assert_allclose(field(gen), before)


def test_update_new_model_keeps_seed():
    gen = make_gen()
    before = field(gen)
    new_model = make_model(var=4.0, len_scale=1.0)
    gen.update(model=new_model)
    # expected = generator built with (var=4, len_scale=1) and kept seed 1234
    expected = field(make_gen(model=make_model(var=4.0, len_scale=1.0)))
    np.testing.assert_allclose(field(gen), expected)
    assert not np.allclose(field(gen), before)
    assert gen.model == new_model


def test_update_model_and_seed_together():
    gen = make_gen()
    new_model = make_model(var=2.0, len_scale=5.0)
    gen.update(model=new_model, seed=7)
    # expected = generator built with (var=2, len_scale=5) and seed 7
    expected = field(make_gen(model=make_model(var=2.0, len_scale=5.0), seed=7))
    np.testing.assert_allclose(field(gen), expected)
    assert gen.model == new_model


def test_update_model_modified_in_place():
    model = make_model()
    gen = make_gen(model=model)
    model.len_scale = 8.0
    gen.update(model=model)
    # len_scale changed 3 -> 8, seed stays 1234
    expected = field(make_gen(model=make_model(len_scale=8.0)))
    np.testing.assert_allclose(field(gen), expected)


def test_update_none_seed_uses_random_seed():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=None)
    # a random seed replaces 1234, so the field should differ from before
    assert not np.allclose(field(gen), before)
    assert gen.model == make_model()


# NOT SETTLED: update(seed=None) on a generator whose seed was already given as None can count as "not different" or as a request for a random seed; should it draw a new seed?
