import astropy.units as u
import numpy as np
import pytest

from plasmapy.formulary.collisions.helio.collisional_analysis import temp_ratio


def inputs(**overrides):
    """
    Constant-background case. All radial exponents are zero, so n_1, v_1 and T_1
    do not depend on which radius they are referred to. theta_0 = 1.2.
    """
    kwargs = {
        "r_0": 0.1 * u.au,
        "r_n": 0.2 * u.au,
        "n_1": 100 * u.cm**-3,
        "n_2": 1e-4 * u.cm**-3,
        "v_1": 400 * u.km / u.s,
        "T_1": 1.0e5 * u.K,
        "T_2": 1.2e5 * u.K,
        "ions": ("p+", "p+"),
        "n_step": 1,
        "density_scale": 0.0,
        "velocity_scale": 0.0,
        "temperature_scale": 0.0,
    }
    kwargs.update(overrides)
    return kwargs


EXAMPLE = {
    "r_0": [0.1, 0.1, 0.1] * u.au,
    "r_n": [1.0, 1.0, 1.0] * u.au,
    "n_1": [300, 400, 500] * u.cm**-3,
    "n_2": [12, 18, 8] * u.cm**-3,
    "v_1": [450, 350, 400] * u.km / u.s,
    "T_1": [1.5e5, 2.1e5, 1.7e5] * u.K,
    "T_2": [2.5e6, 1.8e6, 2.8e6] * u.K,
}


def test_documented_example():
    result = temp_ratio(**EXAMPLE, ions=["p+", "He-4++"])
    # Values printed in the docstring example
    np.testing.assert_allclose(result, [2.78928645, 1.04007, 1.06914], rtol=1e-5)


def test_single_euler_step_proton_proton():
    # A n/(v T^1.5) = 2.6e7 * 100 / (400 * 3.16227766e7) = 0.20554805 per au
    # lambda = 9 + ln(3.16227766e6 * (2/2.2) * sqrt(1.200001)) = 23.962654
    # (1-1.2)(1+1.2e-6) / 2.2^1.5 = -0.06129099
    # dtheta = 0.20554805 * -0.06129099 * 23.962654 * 0.1 au = -0.030188734
    # The regime (theta near 1, tiny eta) makes lambda weakly sensitive to the
    # arrangement of its argument, hence the 1% tolerance on the change.
    change = temp_ratio(**inputs()) - 1.2
    assert change == pytest.approx(-0.030188734, rel=1e-2)


def test_single_euler_step_proton_deuteron():
    # mu_2 = 1.999007, sqrt(mu_1 mu_2) = 1.413862
    # lambda = 9 + ln(3.16227766e6 * (2.999007/3.199007) * sqrt(1.200001))
    #        = 23.993406
    # 1.413862 * -0.20000024 / 3.199007^1.5 = -0.04942135
    # dtheta = 0.20554805 * -0.04942135 * 23.993406 * 0.1 au = -0.02437361
    change = temp_ratio(**inputs(ions=("p+", "D+"))) - 1.2
    assert change == pytest.approx(-0.02437361, rel=1e-2)


def test_two_euler_steps_update_theta():
    # Step 1 (dr = 0.05 au): 1.2 - 0.030188734/2 = 1.18490563
    # lambda = 9 + ln(3.16227766e6 * (2/2.18490563) * sqrt(1.18490663))
    #        = 23.964 (to 3 decimals)
    # f = -0.18490563 / 2.18490563^1.5 = -0.0572552
    # step 2 = 0.20554805 * -0.0572552 * 23.964 * 0.05 = -0.0141012
    # theta = 1.18490563 - 0.0141012 = 1.1708044
    change = temp_ratio(**inputs(n_step=2)) - 1.2
    assert change == pytest.approx(1.1708044 - 1.2, rel=1e-2)


def test_change_is_proportional_to_step_length():
    # One Euler step: dr = 0.1 au versus 0.2 au, ratio = 2
    short = temp_ratio(**inputs()) - 1.2
    long = temp_ratio(**inputs(r_n=0.3 * u.au)) - 1.2
    assert long / short == pytest.approx(2.0, rel=1e-9)


def test_change_is_inversely_proportional_to_speed():
    # lambda has no v dependence, so change(400)/change(800) = 800/400 = 2
    slow = temp_ratio(**inputs()) - 1.2
    fast = temp_ratio(**inputs(v_1=800 * u.km / u.s)) - 1.2
    assert slow / fast == pytest.approx(2.0, rel=1e-9)


@pytest.mark.parametrize("ions", [("p+", "He-4++"), ("p+", "p+")])
def test_equal_temperatures_remain_equal(ions):
    # (1 - theta) = 0, so dtheta/dr = 0
    result = temp_ratio(**inputs(T_2=1.0e5 * u.K, ions=ions, n_step=50))
    assert result == pytest.approx(1.0, abs=1e-12)


def test_zero_distance_returns_initial_ratio():
    # dr = 0, so theta = 3e5 / 1e5 = 3
    result = temp_ratio(**inputs(r_n=0.1 * u.au, T_2=3.0e5 * u.K, n_step=10))
    assert result == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize("T_2", [4.0e5, 5.0e4])
def test_ratio_moves_toward_unity(T_2):
    # theta_0 = 4 or 0.5; the sign of (1 - theta) drives theta toward 1
    theta_0 = T_2 / 1.0e5
    result = temp_ratio(
        **inputs(T_2=T_2 * u.K, n_2=4 * u.cm**-3, ions=("p+", "He-4++"), n_step=100)
    )
    assert min(1.0, theta_0) < result < max(1.0, theta_0)


def test_very_dense_slow_long_transit_thermalizes():
    # A n/(v T^1.5) = 0.2055 * 100 = 20.6 per au over 1 au, many e-folding lengths
    result = temp_ratio(
        **inputs(n_1=1e4 * u.cm**-3, n_2=1e-2 * u.cm**-3, r_n=1.1 * u.au, n_step=1000)
    )
    assert result == pytest.approx(1.0, abs=1e-3)


def test_equivalent_units_give_same_result():
    # 1 cm^-3 = 1e6 m^-3, 400 km/s = 4e5 m/s
    converted = inputs(
        r_0=(0.1 * u.au).to(u.km),
        r_n=(0.2 * u.au).to(u.m),
        n_1=1e8 * u.m**-3,
        n_2=100 * u.m**-3,
        v_1=4e5 * u.m / u.s,
    )
    assert temp_ratio(**converted) == pytest.approx(temp_ratio(**inputs()), rel=1e-9)


def test_defaults_match_documented_values():
    kwargs = {key: value[0] for key, value in EXAMPLE.items()}
    implicit = temp_ratio(**kwargs)
    explicit = temp_ratio(
        **kwargs,
        ions=("p+", "He-4 2+"),
        n_step=100,
        density_scale=-1.8,
        velocity_scale=-0.2,
        temperature_scale=-0.74,
    )
    assert implicit == pytest.approx(explicit, rel=1e-12)


def test_array_input_matches_scalar_calls():
    together = temp_ratio(**EXAMPLE)
    separate = [
        temp_ratio(**{key: value[i] for key, value in EXAMPLE.items()})
        for i in range(3)
    ]
    np.testing.assert_allclose(together, separate, rtol=1e-12)


def test_wrong_units_raise():
    with pytest.raises(u.UnitTypeError):
        temp_ratio(**inputs(T_1=1.0e5 * u.m))


def test_non_quantity_raises_type_error():
    with pytest.raises(TypeError):
        temp_ratio(**inputs(v_1="fast"))


# LOOKS WRONG: the rate has Z_1 Z_2, I would expect Z_1^2 Z_2^2, because the NRL thermal equilibration rate uses the squared charges and A = 2.60e7 follows from that rate.
# LOOKS WRONG: lambda multiplies by Z_1 Z_2 (mu_1 + mu_2)/(theta + mu_2/mu_1), I would expect to divide by it (with a further factor mu_1), because NRL gives lambda = 23 - ln[...] and that factor is inside the subtracted logarithm.
# LOOKS WRONG: lambda contains (n_2 Z_2^2/(n_1 Z_1^2) + theta)^(1/2), I would expect division by (Z_1^2 + n_2 Z_2^2/(n_1 theta))^(1/2), which follows from NRL's (n_1 Z_1^2/T_1 + n_2 Z_2^2/T_2)^(1/2).
# LOOKS WRONG: the rate has (mu_1 mu_2)^(1/2)/(mu_2/mu_1 + theta)^(3/2), I would expect an extra factor mu_1^(-3/2), which comes from factoring mu_1 T_1 out of the NRL denominator (no effect when the primary ion is a proton).

# NOT SETTLED: whether n_1, n_2, v_1, T_1 and T_2 are the values at r_0 or at r_n when the radial exponents are nonzero; at which radius is each input measured, and are they all scaled from there?
