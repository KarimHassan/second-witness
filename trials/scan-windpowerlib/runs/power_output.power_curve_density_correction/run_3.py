import numpy as np
import pandas as pd
import pytest

from windpowerlib.power_output import power_curve_density_correction

RHO_0 = 1.225

# Distinct power values, so that a shifted curve gives a visibly wrong result.
CURVE_V = np.array([3.0, 5.0, 7.0, 9.0, 10.0, 11.0, 14.0, 15.0, 25.0])
CURVE_P = np.array(
    [10e3, 100e3, 300e3, 700e3, 900e3, 1100e3, 1800e3, 1900e3, 2000e3]
)


def _run(wind_speed, density):
    return power_curve_density_correction(
        np.asarray(wind_speed, dtype=float),
        CURVE_V,
        CURVE_P,
        np.asarray(density, dtype=float),
    )


def test_standard_density_returns_power_curve_values_at_curve_points():
    # rho_0 / rho_site = 1, so v_site = v_std for every exponent
    wind_speed = [5.0, 7.0, 9.0, 10.0, 11.0, 14.0, 15.0]
    expected = [100e3, 300e3, 700e3, 900e3, 1100e3, 1800e3, 1900e3]

    result = _run(wind_speed, np.full(7, RHO_0))

    assert np.asarray(result) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "v_std, exponent, power",
    [
        # p = 1/3: v_site = 5 * 1.225**(1/3) = 5 * 1.069987 = 5.34993
        (5.0, 1 / 3, 100e3),
        # p = 1/3: v_site = 7 * 1.069987 = 7.48991
        (7.0, 1 / 3, 300e3),
        # p = 9/15 - 1/6 = 13/30: v_site = 9 * 1.091924 = 9.82732
        (9.0, 13 / 30, 700e3),
        # p = 10/15 - 1/6 = 1/2: v_site = 10 * 1.106797 = 11.06797
        (10.0, 1 / 2, 900e3),
        # p = 11/15 - 1/6 = 17/30: v_site = 11 * 1.121873 = 12.34060
        (11.0, 17 / 30, 1100e3),
        # p = 2/3: v_site = 14 * 1.144873 = 16.02822
        (14.0, 2 / 3, 1800e3),
        # p = 2/3: v_site = 15 * 1.144873 = 17.17309
        (15.0, 2 / 3, 1900e3),
    ],
)
def test_low_density_shifts_curve_point_to_higher_wind_speed(
    v_std, exponent, power
):
    # rho_site = 1.0, so rho_0 / rho_site = 1.225
    v_site = v_std * 1.225 ** exponent

    result = _run([v_site], [1.0])

    assert np.asarray(result) == pytest.approx([power], rel=1e-9)


@pytest.mark.parametrize(
    "v_std, exponent, power",
    [
        # p = 1/3: v_site = 5 * (1.225/1.3)**(1/3) = 5 * 0.980392 = 4.90196
        (5.0, 1 / 3, 100e3),
        # p = 1/2: v_site = 10 * (1.225/1.3)**(1/2) = 10 * 0.970725 = 9.70725
        (10.0, 1 / 2, 900e3),
        # p = 2/3: v_site = 15 * (1.225/1.3)**(2/3) = 15 * 0.961169 = 14.41753
        (15.0, 2 / 3, 1900e3),
    ],
)
def test_high_density_shifts_curve_point_to_lower_wind_speed(
    v_std, exponent, power
):
    v_site = v_std * (1.225 / 1.3) ** exponent

    result = _run([v_site], [1.3])

    assert np.asarray(result) == pytest.approx([power], rel=1e-9)


def test_each_time_step_uses_its_own_density():
    density = [1.0, 1.225, 1.3]
    wind_speed = [
        10.0 * (1.225 / 1.0) ** 0.5,  # = 11.06797
        10.0,  # ratio 1, so v_site = 10
        10.0 * (1.225 / 1.3) ** 0.5,  # = 9.70725
    ]

    result = _run(wind_speed, density)

    # all three correspond to v_std = 10 m/s, i.e. 900 kW
    assert np.asarray(result) == pytest.approx([900e3] * 3, rel=1e-9)


def test_power_is_zero_far_outside_power_curve():
    # For densities 1.0 to 1.3 the curve starts near 3 m/s (2.9 to 3.3)
    # and ends near 25 m/s (24.0 to 28.7), so 1 and 40 m/s are outside
    # both the standard and the corrected curve.
    result = _run([1.0, 40.0, 1.0, 40.0], [1.0, 1.0, 1.3, 1.3])

    assert np.asarray(result) == pytest.approx([0.0] * 4, abs=1e-9)


def test_numpy_input_returns_numpy_array():
    result = _run([5.0, 10.0], [RHO_0, RHO_0])

    assert isinstance(result, np.ndarray)


def test_series_input_returns_series_with_corrected_values():
    wind_speed = pd.Series(
        [
            5.0 * 1.225 ** (1 / 3),  # = 5.34993
            15.0 * 1.225 ** (2 / 3),  # = 17.17309
        ]
    )
    density = pd.Series([1.0, 1.0])

    result = power_curve_density_correction(
        wind_speed, pd.Series(CURVE_V), pd.Series(CURVE_P), density
    )

    assert isinstance(result, pd.Series)
    assert result.to_numpy() == pytest.approx([100e3, 1900e3], rel=1e-9)


# LOOKS WRONG: rho_0 = 1.225 kg/m³ is called the "ambient density", I would expect "standard (reference) air density", because ambient density normally means the local value, which here is rho_site.

# NOT SETTLED: interpolation between power curve points is not stated. Should power between the corrected wind speeds be interpolated linearly or by another method?
# NOT SETTLED: "maximum and minimum wind speed given in the power curve" could mean the standard or the density-corrected curve. Which limits decide where the power is zero?
