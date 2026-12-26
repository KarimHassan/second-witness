import numpy as np
import pytest

from gstools import Gaussian
from gstools.field.generator import Fourier


SEED = 1234
X1 = np.linspace(0.0, 9.0, 19).reshape(1, -1)
X2 = np.array(
    [[0.0, 0.7, 1.9, 3.2, 4.4, 8.1], [0.3, 2.5, 1.1, 5.0, 6.6, 7.7]]
)


def model_1d(var=1.0, len_scale=2.0):
    return Gaussian(dim=1, var=var, len_scale=len_scale)


def model_2d(var=1.0, len_scale=2.0):
    return Gaussian(dim=2, var=var, len_scale=len_scale)


def field(gen, pos):
    return np.array(gen(pos), dtype=float, copy=True)


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def test_update_without_arguments_changes_nothing():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    modes = np.array(gen.modes, copy=True)
    gen.update()
    assert gen.seed == SEED  # default seed=nan keeps the seed
    same(gen.period, [10.0])  # unchanged
    same(gen.mode_no, [16])  # unchanged
    same(gen.modes, modes)
    same(field(gen, X1), before)


def test_update_with_same_model_and_seed_changes_nothing():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    gen.update(model=model_1d(), seed=SEED)
    assert gen.seed == SEED
    same(field(gen, X1), before)


def test_update_seed_matches_fresh_generator():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    gen.update(seed=99)
    fresh = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=99)
    assert gen.seed == 99  # the seed passed in
    same(field(gen, X1), field(fresh, X1))
    assert not np.allclose(field(gen, X1), before)


def test_update_seed_none_draws_new_random_values():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    gen.update(seed=None)
    assert not np.allclose(field(gen, X1), before)


def test_update_model_keeps_seed_and_matches_fresh_generator():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    new = model_1d(var=2.0, len_scale=1.0)
    gen.update(model=new)
    fresh = Fourier(new, period=[10.0], mode_no=[16], seed=SEED)
    assert gen.model == new
    assert gen.seed == SEED  # seed=nan keeps it
    same(field(gen, X1), field(fresh, X1))


def test_update_variance_scales_field_by_square_root():
    gen = Fourier(model_1d(var=1.0), period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    gen.update(model=model_1d(var=4.0))
    # S is proportional to var, amplitude to sqrt(S): sqrt(4 / 1) = 2
    same(field(gen, X1), 2.0 * before)


def test_update_detects_model_modified_in_place():
    model = model_1d(var=1.0)
    gen = Fourier(model, period=[10.0], mode_no=[16], seed=SEED)
    before = field(gen, X1)
    model.var = 9.0
    gen.update(model=model)
    # the model is now different: amplitude factor sqrt(9 / 1) = 3
    same(field(gen, X1), 3.0 * before)


def test_update_model_and_seed_together():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    new = model_1d(var=3.0)
    gen.update(model=new, seed=7)
    fresh = Fourier(new, period=[10.0], mode_no=[16], seed=7)
    assert gen.model == new
    assert gen.seed == 7  # the seed passed in
    same(field(gen, X1), field(fresh, X1))


@pytest.mark.parametrize("period", [5.0, 17.0])
def test_update_period_only(period):
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    gen.update(period=[period])
    fresh = Fourier(model_1d(), period=[period], mode_no=[16], seed=SEED)
    same(gen.period, [period])  # the period passed in
    same(gen.mode_no, [16])  # not passed, so kept
    assert gen.seed == SEED
    same(field(gen, X1), field(fresh, X1))
    # spatial periodicity: u(x + L) = u(x)
    np.testing.assert_allclose(
        field(gen, X1 + period), field(gen, X1), atol=1e-9
    )


def test_update_period_gives_fourier_grid_spacing():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    gen.update(period=[4.0])
    k = np.unique(np.asarray(gen.modes).ravel())
    dk = 2.0 * np.pi / 4.0  # = pi / 2, spacing for period 4
    assert k.size == 16  # one wavenumber per mode
    np.testing.assert_allclose(np.diff(k), dk, rtol=1e-10)
    np.testing.assert_allclose(k / dk, np.round(k / dk), atol=1e-10)


def test_update_mode_no_only():
    gen = Fourier(model_1d(), period=[10.0], mode_no=[16], seed=SEED)
    gen.update(mode_no=[24])
    fresh = Fourier(model_1d(), period=[10.0], mode_no=[24], seed=SEED)
    same(gen.mode_no, [24])  # the number passed in
    same(gen.period, [10.0])  # not passed, so kept
    assert gen.seed == SEED
    assert np.unique(np.asarray(gen.modes).ravel()).size == 24
    same(field(gen, X1), field(fresh, X1))


def test_update_period_and_mode_no_2d():
    gen = Fourier(model_2d(), period=[10.0, 10.0], mode_no=[8, 8], seed=SEED)
    gen.update(period=[6.0, 9.0], mode_no=[10, 12])
    fresh = Fourier(
        model_2d(), period=[6.0, 9.0], mode_no=[10, 12], seed=SEED
    )
    same(gen.period, [6.0, 9.0])
    same(gen.mode_no, [10, 12])
    same(field(gen, X2), field(fresh, X2))
    shift = np.array([[6.0], [9.0]])  # one period in each direction
    np.testing.assert_allclose(
        field(gen, X2 + shift), field(gen, X2), atol=1e-9
    )


def test_update_everything_at_once():
    gen = Fourier(model_2d(), period=[10.0, 10.0], mode_no=[8, 8], seed=SEED)
    new = model_2d(var=2.5, len_scale=1.5)
    gen.update(model=new, seed=5, period=[7.0, 8.0], mode_no=[12, 10])
    fresh = Fourier(new, period=[7.0, 8.0], mode_no=[12, 10], seed=5)
    assert gen.model == new
    assert gen.seed == 5
    same(gen.period, [7.0, 8.0])
    same(gen.mode_no, [12, 10])
    same(field(gen, X2), field(fresh, X2))


# LOOKS WRONG: "If model and seed are not different, nothing will be done", I would expect period and mode_no to be named too, since the same method updates them and a new value should take effect with model and seed unchanged.
# LOOKS WRONG: the amplitude sqrt(2 S(k_i) dk), I would expect sqrt(S(k_i) dk) if the grid holds both positive and negative k, since with cos and sin terms the factor 2 would then give about twice the model variance.
# NOT SETTLED: the grid is only called "equidistant Fourier grid", so which wavenumbers does it contain for a given mode_no (symmetric about zero or non-negative only, and is k = 0 included)?
