import numpy as np
import pytest

from gstools.covmodel.models import Exponential


# With the default len_scale = 1 and rescale s = 1, the normalized lag h equals r,
# so the documented variogram gives cor(h) = 1 - (gamma(h) - n) / var = exp(-h).


def test_cor_at_zero_is_one():
    model = Exponential()
    # exp(-0) = 1
    assert model.cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "h, expected",
    [
        (0.5, 0.6065306597126334),  # exp(-0.5) = 1 / sqrt(e)
        (1.0, 0.36787944117144233),  # exp(-1) = 1 / e
        (2.0, 0.1353352832366127),  # exp(-2) = 1 / e^2
        (3.0, 0.049787068367863944),  # exp(-3) = 1 / e^3
        (10.0, 4.5399929762484854e-05),  # exp(-10) = 1 / e^10
    ],
)
def test_cor_scalar_values(h, expected):
    model = Exponential()
    assert model.cor(h) == pytest.approx(expected, rel=1e-12)


def test_cor_halves_at_log_two():
    model = Exponential()
    # exp(-ln 2) = 1/2
    assert model.cor(np.log(2.0)) == pytest.approx(0.5)


def test_cor_array_input_is_elementwise():
    model = Exponential()
    h = np.array([0.0, 1.0, 2.0, 4.0])
    # exp(0), exp(-1), exp(-2), exp(-4)
    expected = np.array(
        [1.0, 0.36787944117144233, 0.1353352832366127, 0.01831563888873418]
    )
    result = model.cor(h)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_cor_preserves_two_dimensional_shape():
    model = Exponential()
    h = np.array([[0.0, 0.5], [1.5, 2.5]])
    # exp(0), exp(-0.5), exp(-1.5), exp(-2.5)
    expected = np.array(
        [
            [1.0, 0.6065306597126334],
            [0.22313016014842982, 0.0820849986238988],
        ]
    )
    result = model.cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_cor_is_independent_of_variance_and_nugget():
    model = Exponential(var=4.0, nugget=0.7)
    # normalized correlation excludes var = 4 and nugget = 0.7: exp(-1)
    assert model.cor(1.0) == pytest.approx(0.36787944117144233)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cor_is_independent_of_dimension(dim):
    model = Exponential(dim=dim)
    # the documented formula has no dimension term: exp(-2)
    assert model.cor(2.0) == pytest.approx(0.1353352832366127)


def test_cor_multiplicative_property():
    model = Exponential()
    # exp(-(0.7 + 1.3)) = exp(-0.7) * exp(-1.3)
    assert model.cor(2.0) == pytest.approx(model.cor(0.7) * model.cor(1.3))


def test_cor_is_strictly_decreasing_and_bounded():
    model = Exponential()
    result = model.cor(np.linspace(0.0, 20.0, 201))
    # exp(-h) lies in (0, 1] and decreases for h >= 0
    assert np.all(np.diff(result) < 0)
    assert np.all(result > 0)
    assert np.all(result <= 1)


# NOT SETTLED: whether `h` in `cor(h)` is r/len_scale with `rescale` applied inside, or already s*r/len_scale (or a raw distance r), which changes results when len_scale or rescale is not 1; what exactly should the caller pass as `h`?
