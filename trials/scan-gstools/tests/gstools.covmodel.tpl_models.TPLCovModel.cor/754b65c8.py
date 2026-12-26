import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLCovModel


class RationalTPL(TPLCovModel):
    """TPL model with a known correlation function, to isolate `cor`.

    `cor` is the normalized form of `correlation`: with no lower truncation
    and rescale=1, the normalized distance is h = r / len_scale.
    """

    def correlation(self, r):
        return 1.0 / (1.0 + np.abs(np.asarray(r, dtype=float)))


def make_model(len_scale, **kwargs):
    return RationalTPL(len_scale=len_scale, rescale=1.0, **kwargs)


def test_cor_at_zero_is_one():
    model = make_model(4.0)
    # r = 0 * 4 = 0, so 1 / (1 + 0) = 1
    assert model.cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "len_scale, h, expected",
    [
        (1.0, 1.0, 0.5),  # r = 1 * 1 = 1, so 1 / (1 + 1) = 0.5
        (4.0, 0.5, 1.0 / 3.0),  # r = 0.5 * 4 = 2, so 1 / (1 + 2) = 1/3
        (4.0, 1.0, 0.2),  # r = 1 * 4 = 4, so 1 / (1 + 4) = 0.2
        (0.5, 6.0, 0.25),  # r = 6 * 0.5 = 3, so 1 / (1 + 3) = 0.25
        (10.0, 2.0, 1.0 / 21.0),  # r = 2 * 10 = 20, so 1 / (1 + 20) = 1/21
    ],
)
def test_cor_takes_distance_normalized_by_length_scale(len_scale, h, expected):
    model = make_model(len_scale)
    assert model.cor(h) == pytest.approx(expected)


def test_cor_handles_arrays_elementwise():
    model = make_model(2.0)
    h = np.array([0.0, 0.5, 1.5, 4.5])
    # r = 2 * h = [0, 1, 3, 9], so 1 / (1 + r) = [1, 1/2, 1/4, 1/10]
    expected = np.array([1.0, 0.5, 0.25, 0.1])
    result = model.cor(h)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected)


def test_cor_does_not_depend_on_variance_or_nugget():
    model = make_model(3.0, var=7.0, nugget=0.5)
    # r = 1 * 3 = 3, so 1 / (1 + 3) = 0.25; a correlation excludes var and nugget
    assert model.cor(1.0) == pytest.approx(0.25)


def test_cor_follows_changed_length_scale():
    model = make_model(1.0)
    model.len_scale = 9.0
    # r = 1 * 9 = 9, so 1 / (1 + 9) = 0.1
    assert model.cor(1.0) == pytest.approx(0.1)


# NOT SETTLED: "normalized" names no length when the lower truncation is non-zero; should h be r divided by the rescaled len_scale or by the rescaled upper truncation?
# NOT SETTLED: no formula is given for the truncated-power-law correlation that `cor` normalizes; which equation in terms of h, the Hurst coefficient and the truncation lengths should it return?
