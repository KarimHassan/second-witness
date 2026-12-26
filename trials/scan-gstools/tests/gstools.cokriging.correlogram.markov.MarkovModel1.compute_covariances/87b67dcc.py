import numpy as np
import pytest

import gstools as gs
from gstools.cokriging.correlogram.markov import MarkovModel1


def make_mm1(
    var=4.0,
    nugget=0.0,
    cross_corr=0.5,
    secondary_var=9.0,
    model_cls=gs.Gaussian,
    len_scale=10.0,
    **kwargs,
):
    model = model_cls(dim=2, var=var, len_scale=len_scale, nugget=nugget)
    return MarkovModel1(model, cross_corr, secondary_var, **kwargs)


def test_returns_three_values_in_documented_order():
    c_z0, c_y0, c_yz0 = make_mm1().compute_covariances()
    assert c_z0 == pytest.approx(4.0)  # sill = var + nugget = 4 + 0
    assert c_y0 == pytest.approx(9.0)  # secondary_var as specified
    assert c_yz0 == pytest.approx(3.0)  # 0.5 * sqrt(9 * 4) = 0.5 * 6


def test_primary_variance_is_sill_including_nugget():
    mm1 = make_mm1(var=3.0, nugget=1.0, cross_corr=0.8, secondary_var=25.0)
    c_z0, c_y0, c_yz0 = mm1.compute_covariances()
    assert c_z0 == pytest.approx(4.0)  # sill = 3 + 1
    assert c_y0 == pytest.approx(25.0)  # as specified
    assert c_yz0 == pytest.approx(8.0)  # 0.8 * sqrt(25 * 4) = 0.8 * 10


@pytest.mark.parametrize(
    "cross_corr, expected",
    [
        (-1.0, -6.0),  # -1.0 * sqrt(9 * 4)
        (-0.25, -1.5),  # -0.25 * 6
        (0.0, 0.0),  # 0.0 * 6
        (0.7, 4.2),  # 0.7 * 6
        (1.0, 6.0),  # 1.0 * 6
    ],
)
def test_cross_covariance_sign_and_magnitude(cross_corr, expected):
    c_z0, c_y0, c_yz0 = make_mm1(cross_corr=cross_corr).compute_covariances()
    assert c_z0 == pytest.approx(4.0)  # 4 + 0
    assert c_y0 == pytest.approx(9.0)  # as specified
    assert c_yz0 == pytest.approx(expected)


def test_non_square_variances():
    mm1 = make_mm1(var=2.0, cross_corr=0.6, secondary_var=3.0)
    c_z0, c_y0, c_yz0 = mm1.compute_covariances()
    assert c_z0 == pytest.approx(2.0)  # 2 + 0
    assert c_y0 == pytest.approx(3.0)  # as specified
    assert c_yz0 == pytest.approx(0.6 * np.sqrt(6.0))  # 0.6 * sqrt(3 * 2)


@pytest.mark.parametrize(
    "var, secondary_var, expected",
    [
        (1e-8, 4e-8, 1e-8),  # 0.5 * sqrt(4e-8 * 1e-8) = 0.5 * 2e-8
        (1e8, 4e8, 1e8),  # 0.5 * sqrt(4e8 * 1e8) = 0.5 * 2e8
        (1e-4, 1e4, 0.5),  # 0.5 * sqrt(1e4 * 1e-4) = 0.5 * 1
    ],
)
def test_extreme_variance_scales(var, secondary_var, expected):
    mm1 = make_mm1(var=var, secondary_var=secondary_var)
    c_z0, c_y0, c_yz0 = mm1.compute_covariances()
    assert c_z0 == pytest.approx(var, rel=1e-10, abs=0)  # var + 0
    assert c_y0 == pytest.approx(secondary_var, rel=1e-10, abs=0)
    assert c_yz0 == pytest.approx(expected, rel=1e-10, abs=0)


@pytest.mark.parametrize("model_cls", [gs.Gaussian, gs.Exponential, gs.Spherical])
@pytest.mark.parametrize("len_scale", [0.1, 1.0, 500.0])
def test_zero_lag_values_independent_of_model_shape(model_cls, len_scale):
    mm1 = make_mm1(nugget=5.0, model_cls=model_cls, len_scale=len_scale)
    c_z0, c_y0, c_yz0 = mm1.compute_covariances()
    assert c_z0 == pytest.approx(9.0)  # sill = 4 + 5
    assert c_y0 == pytest.approx(9.0)  # as specified
    assert c_yz0 == pytest.approx(4.5)  # 0.5 * sqrt(9 * 9)


def test_means_do_not_affect_covariances():
    mm1 = make_mm1(primary_mean=100.0, secondary_mean=-50.0)
    c_z0, c_y0, c_yz0 = mm1.compute_covariances()
    assert c_z0 == pytest.approx(4.0)  # 4 + 0
    assert c_y0 == pytest.approx(9.0)  # as specified
    assert c_yz0 == pytest.approx(3.0)  # 0.5 * sqrt(9 * 4)


def test_repeated_calls_are_consistent():
    mm1 = make_mm1()
    first = mm1.compute_covariances()
    second = mm1.compute_covariances()
    assert first == pytest.approx((4.0, 9.0, 3.0))  # (4+0, 9, 0.5*6)
    assert second == pytest.approx((4.0, 9.0, 3.0))  # unchanged

# LOOKS WRONG: "MM1 implies rho_Y(h) = rho_Z(h)" (and that both variables share the primary structure), I would expect only rho_YZ(h) = rho_YZ(0) * rho_Z(h), because MM1's screening assumption does not constrain the secondary variable's autocorrelation.
