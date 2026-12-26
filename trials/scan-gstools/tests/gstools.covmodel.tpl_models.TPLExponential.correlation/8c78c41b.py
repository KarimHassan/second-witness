import numpy as np
import pytest

from gstools.covmodel.tpl_models import TPLExponential

# Documented variogram: gamma = var * (1 - rho), so
#   rho(r) = 2H * (lu^2H E_{1+2H}(r/lu) - ll^2H E_{1+2H}(r/ll))
#            / (lu^2H - ll^2H),   with lu = ll + len_scale
# For H = 0.5, E_2(x) = exp(-x) - x * E_1(x), using tabulated E_1:
#   E_1(0.25) = 1.04428263444374, E_1(0.5) = 0.55977359477616
#   E_1(1)    = 0.21938393439552, E_1(2)   = 0.04890051070806
E2_025 = 0.51773012446047  # 0.77880078307140 - 0.25 * 1.04428263444374
E2_05 = 0.32664386232455  # 0.60653065971263 - 0.5 * 0.55977359477616
E2_1 = 0.14849550677592  # 0.36787944117144 - 1 * 0.21938393439552
E2_2 = 0.03753426182049  # 0.13533528323661 - 2 * 0.04890051070806

RTOL = 1e-7
ATOL = 1e-10


def superposition(r, hurst, len_low, len_up):
    """Evaluate the documented superposition integral by Gauss quadrature.

    rho(r) = int l^(2H-1) exp(-r/l) dl / int l^(2H-1) dl over [len_low, len_up].
    With t = log(l) this is a weighted mean with weight exp(2H t).
    """
    nodes, weights = np.polynomial.legendre.leggauss(200)
    low, up = np.log(len_low), np.log(len_up)
    t = 0.5 * (up - low) * nodes + 0.5 * (up + low)
    weight = weights * np.exp(2 * hurst * t)
    r = np.atleast_1d(r)
    values = np.exp(-r[:, None] / np.exp(t))
    return values @ weight / np.sum(weight)


@pytest.mark.parametrize(
    "r, expected",
    [
        (0.25, E2_025),  # 2H = 1, lu = 1: rho = E_2(0.25)
        (0.5, E2_05),  # rho = E_2(0.5)
        (1.0, E2_1),  # rho = E_2(1)
        (2.0, E2_2),  # rho = E_2(2)
    ],
)
def test_correlation_default_parameters(r, expected):
    model = TPLExponential()
    assert model.correlation(r) == pytest.approx(expected, rel=RTOL)


def test_correlation_len_scale_sets_upper_truncation():
    model = TPLExponential(len_scale=2.0, hurst=0.5)
    # lu = 0 + 2: rho(1) = E_2(1 / 2)
    assert model.correlation(1.0) == pytest.approx(E2_05, rel=RTOL)
    # rho(4) = E_2(4 / 2)
    assert model.correlation(4.0) == pytest.approx(E2_2, rel=RTOL)


@pytest.mark.parametrize(
    "r, expected",
    [
        # lu = 1 + 1 = 2, 2H = 1: rho = (2 E_2(r/2) - 1 E_2(r/1)) / (2 - 1)
        (0.5, 0.70881638659639),  # 2 * E2_025 - E2_05
        (1.0, 0.50479221787318),  # 2 * E2_05 - E2_1
        (2.0, 0.25945675173135),  # 2 * E2_1 - E2_2
    ],
)
def test_correlation_with_lower_truncation(r, expected):
    model = TPLExponential(len_low=1.0, len_scale=1.0, hurst=0.5)
    assert model.correlation(r) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("r", [0.1, 0.5, 1.0, 3.0])
def test_correlation_quarter_hurst_closed_form(r):
    # E_{1/2}(x) = sqrt(pi/x) erfc(sqrt(x)) and
    # E_{3/2}(x) = (exp(-x) - x E_{1/2}(x)) / (1/2), hence for H = 0.25, lu = 1
    # rho = 0.5 E_{3/2}(r) = exp(-r) - sqrt(pi r) erfc(sqrt(r))
    from math import erfc, exp, pi, sqrt

    expected = exp(-r) - sqrt(pi * r) * erfc(sqrt(r))
    model = TPLExponential(hurst=0.25)
    assert model.correlation(r) == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize(
    "hurst, len_low, len_scale",
    [
        (0.1, 0.5, 2.0),
        (0.25, 1.0, 3.0),
        (0.4, 0.2, 5.0),
        (0.5, 2.0, 0.5),
    ],
)
def test_correlation_matches_superposition_integral(hurst, len_low, len_scale):
    r = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    model = TPLExponential(hurst=hurst, len_low=len_low, len_scale=len_scale)
    # lu = len_low + len_scale; expected is the documented integral
    expected = superposition(r, hurst, len_low, len_low + len_scale)
    np.testing.assert_allclose(
        model.correlation(r), expected, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("len_low", [0.0, 0.5])
@pytest.mark.parametrize("hurst", [0.1, 0.25, 0.4])
def test_correlation_is_one_at_origin(hurst, len_low):
    model = TPLExponential(hurst=hurst, len_low=len_low, len_scale=2.0)
    # E_{1+2H}(0) = 1/(2H): rho = 2H (lu^2H - ll^2H) / (2H (lu^2H - ll^2H)) = 1
    assert model.correlation(0.0) == pytest.approx(1.0, abs=1e-6)


def test_correlation_array_input():
    model = TPLExponential(hurst=0.5)
    r = np.array([0.25, 0.5, 1.0, 2.0])
    result = model.correlation(r)
    assert np.shape(result) == r.shape
    # lu = 1, 2H = 1: rho = E_2(r)
    np.testing.assert_allclose(
        result, [E2_025, E2_05, E2_1, E2_2], rtol=RTOL
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_correlation_independent_of_dim_var_and_nugget(dim):
    model = TPLExponential(dim=dim, var=4.0, nugget=0.7, hurst=0.5)
    # normalized correlation: var and nugget do not enter, rho(1) = E_2(1)
    assert model.correlation(1.0) == pytest.approx(E2_1, rel=RTOL)


def test_correlation_invariant_under_joint_length_scaling():
    r = np.array([0.2, 1.0, 3.0])
    base = TPLExponential(hurst=0.3, len_low=0.5, len_scale=1.5)
    scaled = TPLExponential(hurst=0.3, len_low=5.0, len_scale=15.0)
    # rho depends only on r/ll and r/lu and ll/lu, so factor 10 cancels
    np.testing.assert_allclose(
        scaled.correlation(10 * r), base.correlation(r), rtol=RTOL, atol=ATOL
    )


# LOOKS WRONG: the Notes state 0 < H < 1/2 but "Other Parameters" gives hurst the standard range (0, 1) with default 0.5; I would expect one consistent range, since for exponential modes Di Federico and Neuman restrict H to below 1/2.

# NOT SETTLED: how `rescale` enters the correlation is not given by any formula; does it divide both len_low and len_up, so that the arguments become r * rescale / len_low and r * rescale / len_up?
