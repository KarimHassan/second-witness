import astropy.units as u
import numpy as np
import pytest

from plasmapy.formulary.collisions.helio.collisional_analysis import temp_ratio

# Value tests use singly charged ions (Z1 = Z2 = 1) and theta close to 1.
# There the documented equations agree closely with the NRL forms, so the
# results do not hinge on the doubtful terms listed at the end of this file.

A = 2.60e7  # documented constant
MU_HE = 3.9731  # He-4+ / proton mass: (4.002603 - 0.000549) / 1.007276


def run(**overrides):
    kwargs = {
        "r_0": 0.1 * u.au,
        "r_n": 1.0 * u.au,
        "n_1": 50 * u.cm**-3,
        "n_2": 5e-5 * u.cm**-3,
        "v_1": 400 * u.km / u.s,
        "T_1": 1e5 * u.K,
        "T_2": 1.2e5 * u.K,
        "ions": ("p+", "He-4+"),
        "n_step": 1000,
    }
    kwargs.update(overrides)
    return temp_ratio(**kwargs)


def scalar(result):
    return float(np.squeeze(np.asarray(result)))


def reference(
    theta0,
    r0=0.1,
    rn=1.0,
    n=50.0,
    eta=1e-6,
    v=400.0,
    T=1e5,
    mu2=MU_HE,
    a=-1.8,
    b=-0.2,
    c=-0.74,
):
    """RK4 solution of the documented equations for mu1 = Z1 = Z2 = 1."""

    def rate(r, theta):
        # n(r), v(r), T(r) follow the documented power laws from r_0
        nr = n * (r / r0) ** a
        vr = v * (r / r0) ** b
        Tr = T * (r / r0) ** c
        # lambda = 9 + ln[(T^3/n)^0.5 (1+mu2)/(theta+mu2) (eta+theta)^0.5]
        lam = 9 + np.log(
            np.sqrt(Tr**3 / nr) * (1 + mu2) / (theta + mu2) * np.sqrt(eta + theta)
        )
        # A n/(v T^1.5) mu2^0.5 (1-theta)(1+eta theta)/(mu2+theta)^1.5 lambda
        return (
            A
            * nr
            / (vr * Tr**1.5)
            * np.sqrt(mu2)
            * (1 - theta)
            * (1 + eta * theta)
            / (mu2 + theta) ** 1.5
            * lam
        )

    h = (rn - r0) / 2000
    r, theta = r0, theta0
    for _ in range(2000):
        k1 = rate(r, theta)
        k2 = rate(r + h / 2, theta + h * k1 / 2)
        k3 = rate(r + h / 2, theta + h * k2 / 2)
        k4 = rate(r + h, theta + h * k3)
        theta += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        r += h
    return theta


def test_single_euler_step_hand_calculation():
    result = run(r_0=1.0 * u.au, r_n=1.01 * u.au, n_step=1)
    # n/(v T^1.5) = 50/(400 * 3.1623e7) = 3.953e-9; times A = 0.10277
    # times sqrt(3.9731) = 1.9933, times (1 - 1.2) = -0.2,
    # divided by (3.9731 + 1.2)^1.5 = 11.766 gives -3.482e-3
    # lambda = 9 + ln(4.4721e6 * 4.9731/5.1731 * sqrt(1.2)) = 24.365
    # delta = -3.482e-3 * 24.365 * 0.01 au = -8.483e-4
    assert scalar(result) - 1.2 == pytest.approx(-8.483e-4, rel=0.02)


@pytest.mark.parametrize("theta0", [0.8, 1.2])
def test_default_radial_scaling(theta0):
    result = scalar(run(T_2=theta0 * 1e5 * u.K))
    # RK4 of the documented ODE with n ~ r^-1.8, v ~ r^-0.2, T ~ r^-0.74
    expected = reference(theta0)
    assert result - theta0 == pytest.approx(expected - theta0, rel=0.02)


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [(0.0, 0.0, 0.0), (-2.0, -0.2, -0.74), (-1.8, 0.3, -0.74), (-1.8, -0.2, -1.0)],
)
def test_custom_radial_scaling(a, b, c):
    result = scalar(
        run(density_scale=a, velocity_scale=b, temperature_scale=c)
    )
    # RK4 of the documented ODE with the exponents (a, b, c)
    expected = reference(1.2, a=a, b=b, c=c)
    assert result - 1.2 == pytest.approx(expected - 1.2, rel=0.02)


def test_finite_secondary_density_single_step():
    result = scalar(
        run(r_0=1.0 * u.au, r_n=1.01 * u.au, n_2=10 * u.cm**-3, n_step=1)
    )
    # eta = 10/50 = 0.2, so 1 + eta*theta = 1.24
    # trace result -8.483e-4 has 1 + eta*theta = 1.0000012 and lambda = 24.365
    # new lambda = 24.365 + 0.5*ln(1.4/1.2) = 24.442
    # delta = -8.483e-4 * 1.24 * 24.442/24.365 = -1.0552e-3
    assert result - 1.2 == pytest.approx(-1.0552e-3, rel=0.02)


@pytest.mark.parametrize("ions", [("p+", "He-4+"), ("p+", "He-4++")])
def test_equal_temperatures_stay_equal(ions):
    result = run(T_2=1e5 * u.K, ions=ions)
    # (1 - theta) = 0, so d(theta)/dr = 0 and theta stays 1e5/1e5 = 1
    assert scalar(result) == pytest.approx(1.0, abs=1e-12)


def test_zero_distance_returns_initial_ratio():
    result = run(r_n=0.1 * u.au)
    # integration length 0, so theta = 1.2e5/1e5 = 1.2
    assert scalar(result) == pytest.approx(1.2, rel=1e-12)


@pytest.mark.parametrize("theta0", [0.5, 3.0])
def test_default_ions_relax_towards_unity(theta0):
    result = scalar(run(T_2=theta0 * 1e5 * u.K, n_2=2 * u.cm**-3, ions=("p+", "He-4++")))
    # sign of (1 - theta) drives theta towards 1 without crossing it
    assert min(theta0, 1) < result < max(theta0, 1)


def test_denser_plasma_thermalizes_more():
    thin = scalar(run(n_1=5 * u.cm**-3, n_2=5e-6 * u.cm**-3))
    dense = scalar(run(n_1=50 * u.cm**-3))
    # rate is proportional to n_1 (lambda varies only logarithmically)
    assert 1 < dense < thin < 1.2


def test_equivalent_units_give_same_result():
    base = scalar(run())
    converted = scalar(
        run(
            r_0=(0.1 * u.au).to(u.km),
            r_n=(1.0 * u.au).to(u.m),
            n_1=5e7 * u.m**-3,
            n_2=50 * u.m**-3,
            v_1=4e5 * u.m / u.s,
        )
    )
    # 50 cm^-3 = 5e7 m^-3, 5e-5 cm^-3 = 50 m^-3, 400 km/s = 4e5 m/s
    assert converted == pytest.approx(base, rel=1e-10)


def test_array_input_matches_elementwise_calls():
    result = run(
        r_0=[0.1, 0.1] * u.au,
        r_n=[1.0, 1.0] * u.au,
        n_1=[50, 50] * u.cm**-3,
        n_2=[5e-5, 5e-5] * u.cm**-3,
        v_1=[400, 400] * u.km / u.s,
        T_1=[1e5, 1e5] * u.K,
        T_2=[1.2e5, 0.8e5] * u.K,
    )
    # each element is an independent parcel with the same inputs as a scalar call
    expected = [scalar(run()), scalar(run(T_2=0.8e5 * u.K))]
    assert len(result) == 2
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rtol=1e-10)


def test_documented_example_inputs_move_towards_unity():
    result = temp_ratio(
        r_0=[0.1, 0.1, 0.1] * u.au,
        r_n=[1.0, 1.0, 1.0] * u.au,
        n_1=[300, 400, 500] * u.cm**-3,
        n_2=[12, 18, 8] * u.cm**-3,
        v_1=[450, 350, 400] * u.km / u.s,
        T_1=[1.5e5, 2.1e5, 1.7e5] * u.K,
        T_2=[2.5e6, 1.8e6, 2.8e6] * u.K,
        ions=["p+", "He-4++"],
    )
    # initial ratios: 25/1.5 = 16.67, 18/2.1 = 8.571, 28/1.7 = 16.47
    assert len(result) == 3
    for theta, theta0 in zip(result, [25 / 1.5, 18 / 2.1, 28 / 1.7]):
        assert 1 < float(theta) < theta0


@pytest.mark.parametrize("name", ["r_0", "r_n", "n_1", "n_2", "v_1", "T_1", "T_2"])
def test_wrong_units_raise(name):
    # kilograms cannot convert to length, density, speed or temperature
    with pytest.raises(u.UnitTypeError):
        run(**{name: 1.0 * u.kg})


@pytest.mark.parametrize("name", ["r_0", "n_1", "v_1", "T_1"])
def test_non_quantity_string_raises_type_error(name):
    # a string cannot be converted into a Quantity
    with pytest.raises(TypeError):
        run(**{name: "not a quantity"})


# LOOKS WRONG: the rate has Z1 Z2, but I expect Z1^2 Z2^2, because NRL energy exchange scales that way and A = 2.60e7 contains no charge factor (factor of 2 for p+ with He-4++).
# LOOKS WRONG: lambda adds ln of Z1Z2(mu1+mu2)/(theta+mu2/mu1) times (n2Z2^2/(n1Z1^2)+theta)^0.5, but NRL gives 9 + ln of (T1^3/n1)^0.5 (theta+mu2/mu1) mu1/(Z1Z2(mu1+mu2)) (Z1^2+n2Z2^2/(n1 theta))^-0.5.
# LOOKS WRONG: the example returns 2.79, 1.04, 1.07, but my rough hand integration of the stated equations from r_0 to r_n leaves the first ratio near 13 (near 10 with Z^2), so the example or the equations disagree.
# LOOKS WRONG: the rate has (mu1 mu2)^0.5 over (mu2/mu1+theta)^1.5, but I expect mu2^0.5/mu1, because factoring mu1 T1 out of (mu1 T2 + mu2 T1)^1.5 gives that (same only when mu1 = 1).
# NOT SETTLED: only the primary ion's density is said to scale with radius; does n_2 scale the same way, keeping n_2/n_1 constant?
# NOT SETTLED: mu is never defined; is it the ion mass divided by the proton mass or by the atomic mass unit?
