import numpy as np
import pytest

import gstools as gs
from gstools.field.generator import RandMeth

POS = np.array(
    [
        [0.0, 0.7, 1.9, 3.2, 5.5],
        [0.0, 1.3, 0.4, 2.8, 4.1],
    ]
)
MODES = 64


def make_model(cls=gs.Gaussian, var=1.0, len_scale=2.0):
    return cls(dim=2, var=var, len_scale=len_scale)


def make_gen(model=None, seed=1234):
    if model is None:
        model = make_model()
    return RandMeth(model, mode_no=MODES, seed=seed)


def field(gen):
    return np.array(gen(POS), copy=True)


def test_update_without_arguments_does_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update()
    # no model and seed=nan (keep) -> identical field
    np.testing.assert_array_equal(field(gen), before)
    # seed stays 1234
    assert gen.seed == 1234


def test_update_with_same_seed_does_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=1234)
    # seed is not different -> identical field
    np.testing.assert_array_equal(field(gen), before)
    assert gen.seed == 1234


def test_update_with_equal_model_does_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update(model=make_model())
    # an equal model is not a different model -> identical field
    np.testing.assert_array_equal(field(gen), before)
    assert gen.seed == 1234


def test_update_with_equal_model_and_same_seed_does_nothing():
    gen = make_gen()
    before = field(gen)
    gen.update(model=make_model(), seed=1234)
    # neither is different -> identical field
    np.testing.assert_array_equal(field(gen), before)


def test_update_new_seed_matches_fresh_generator():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=99)
    # expected: the field of a generator built directly with seed 99
    expected = field(make_gen(seed=99))
    assert gen.seed == 99
    np.testing.assert_allclose(field(gen), expected)
    assert not np.allclose(field(gen), before)


def test_update_back_to_old_seed_restores_field():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=99)
    gen.update(seed=1234)
    # same model and seed as at the start -> same field
    np.testing.assert_allclose(field(gen), before)


def test_update_seed_zero_is_a_real_seed():
    gen = make_gen()
    gen.update(seed=0)
    # 0 is an int seed, neither None nor nan
    assert gen.seed == 0
    np.testing.assert_allclose(field(gen), field(make_gen(seed=0)))


def test_update_variance_keeps_seed_and_scales_field():
    gen = make_gen()
    before = field(gen)
    gen.update(model=make_model(var=4.0))
    assert gen.seed == 1234
    assert gen.model == make_model(var=4.0)
    # u ~ sqrt(var / N); same seed, so the factor is sqrt(4 / 1) = 2
    np.testing.assert_allclose(field(gen), 2.0 * before)


@pytest.mark.parametrize(
    "new_model",
    [
        make_model(len_scale=5.0),
        make_model(cls=gs.Exponential),
    ],
)
def test_update_new_model_matches_fresh_generator(new_model):
    gen = make_gen()
    before = field(gen)
    gen.update(model=new_model)
    assert gen.model == new_model
    assert gen.seed == 1234
    # expected: the field of a generator built with the new model and seed 1234
    np.testing.assert_allclose(field(gen), field(make_gen(model=new_model)))
    assert not np.allclose(field(gen), before)


def test_update_model_and_seed_together():
    gen = make_gen()
    new_model = make_model(cls=gs.Exponential, var=3.0)
    gen.update(model=new_model, seed=7)
    assert gen.model == new_model
    assert gen.seed == 7
    # expected: the field of a generator built with both new values
    expected = field(make_gen(model=new_model, seed=7))
    np.testing.assert_allclose(field(gen), expected)


def test_update_keeps_mode_number():
    gen = make_gen()
    gen.update(model=make_model(var=2.0), seed=5)
    # update only changes model and seed, so mode_no stays 64
    assert gen.mode_no == 64


def test_update_seed_none_draws_random_seed():
    gen = make_gen()
    before = field(gen)
    gen.update(seed=None)
    first = field(gen)
    # None -> random seed, so the field differs from the seed 1234 field
    assert not np.allclose(first, before)


def test_update_seed_none_twice_gives_new_randomness():
    gen = make_gen(seed=None)
    first = field(gen)
    gen.update(seed=None)
    # each None requests a random seed -> a different field
    assert not np.allclose(field(gen), first)


def test_update_new_model_with_nan_keeps_random_seed():
    gen = make_gen(seed=None)
    before = field(gen)
    gen.update(model=make_model(var=4.0), seed=np.nan)
    # nan keeps the actual (randomly chosen) seed, so only var changes:
    # factor sqrt(4 / 1) = 2
    np.testing.assert_allclose(field(gen), 2.0 * before)


# NOT SETTLED: a model changed in place and passed to update again may or may not count as "different"; should the generator compare against a snapshot of the model or against the object itself?
