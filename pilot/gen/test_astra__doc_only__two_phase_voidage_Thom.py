# generated: astra / doc-only / two_phase_voidage.Thom
import numpy as np
import pytest

from fluids.two_phase_voidage import Thom


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug, expected",
    [
        # alpha = 1 / (1 + (0.6/0.4) * (2.5/800)^0.89 * (1e-3/1e-5)^0.18)
        (0.4, 800.0, 2.5, 1e-3, 1e-5, 0.9801482164042417),
        # alpha = 1 / (1 + (0.5/0.5) * 1^0.89 * 1^0.18) = 1/2
        (0.5, 100.0, 100.0, 1e-4, 1e-4, 0.5),
        # alpha = 1 / (1 + (0.75/0.25) * 1^0.89 * 1^0.18) = 1/4
        (0.25, 50.0, 50.0, 2e-5, 2e-5, 0.25),
        # alpha = 1 / (1 + (0.25/0.75) * 1^0.89 * 1^0.18) = 3/4
        (0.75, 200.0, 200.0, 3e-4, 3e-4, 0.75),
        # alpha = 1 / (1 + (0/1) * (5/900)^0.89 * (4e-4/2e-5)^0.18) = 1
        (1.0, 900.0, 5.0, 4e-4, 2e-5, 1.0),
    ],
)
def test_thom_reference_values(x, rhol, rhog, mul, mug, expected):
    assert Thom(x, rhol, rhog, mul, mug) == pytest.approx(
        expected, rel=1e-13, abs=0.0
    )


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug, expected",
    [
        # Density ratio = 10^-3, viscosity ratio = 1, (1-x)/x = 1.
        # alpha = 1 / (1 + 10^(-3 * 0.89)) = 1 / (1 + 10^-2.67)
        (0.5, 1000.0, 1.0, 1e-4, 1e-4, 1.0 / (1.0 + 10.0**-2.67)),
        # Density ratio = 1, viscosity ratio = 10^2, (1-x)/x = 1.
        # alpha = 1 / (1 + 10^(2 * 0.18)) = 1 / (1 + 10^0.36)
        (0.5, 100.0, 100.0, 1e-3, 1e-5, 1.0 / (1.0 + 10.0**0.36)),
        # Density ratio = 10^-2, viscosity ratio = 10, (1-x)/x = 4.
        # alpha = 1 / (1 + 4 * 10^(-1.78 + 0.18)) = 1 / (1 + 4 * 10^-1.60)
        (0.2, 800.0, 8.0, 2e-4, 2e-5, 1.0 / (1.0 + 4.0 * 10.0**-1.60)),
        # Density ratio = 10^-1, viscosity ratio = 10^2, (1-x)/x = 1/4.
        # alpha = 1 / (1 + 0.25 * 10^(-0.89 + 0.36))
        (0.8, 600.0, 60.0, 1e-3, 1e-5, 1.0 / (1.0 + 0.25 * 10.0**-0.53)),
        # Density ratio = 10^-2, viscosity ratio = 10^-1, (1-x)/x = 3.
        # alpha = 1 / (1 + 3 * 10^(-1.78 - 0.18))
        (0.25, 500.0, 5.0, 1e-5, 1e-4, 1.0 / (1.0 + 3.0 * 10.0**-1.96)),
        # Density ratio = 10^-3, viscosity ratio = 10^2, (1-x)/x = 999999.
        # alpha = 1 / (1 + 999999 * 10^(-2.67 + 0.36))
        (1e-6, 1000.0, 1.0, 1e-3, 1e-5, 1.0 / (1.0 + 999999.0 * 10.0**-2.31)),
        # Density ratio = 10^-1, viscosity ratio = 10, (1-x)/x = 1/999999.
        # alpha = 1 / (1 + 10^(-0.89 + 0.18) / 999999)
        (0.999999, 700.0, 70.0, 3e-4, 3e-5, 1.0 / (1.0 + 10.0**-0.71 / 999999.0)),
    ],
)
def test_thom_density_viscosity_and_quality(x, rhol, rhog, mul, mug, expected):
    assert Thom(x, rhol, rhog, mul, mug) == pytest.approx(
        expected, rel=1e-13, abs=0.0
    )


@pytest.mark.parametrize(
    "x, rhol, rhog, mul, mug",
    [
        (0.013, 958.4, 0.597, 2.82e-4, 1.23e-5),
        (0.137, 887.2, 5.146, 1.50e-4, 1.51e-5),
        (0.463, 721.5, 36.7, 8.90e-5, 1.93e-5),
        (0.819, 482.3, 154.8, 5.62e-5, 2.74e-5),
        (0.975, 312.7, 241.6, 3.91e-5, 3.14e-5),
    ],
)
def test_thom_independent_logarithmic_calculation(x, rhol, rhog, mul, mug):
    # Taking logs of (1-alpha)/alpha gives
    # log((1-x)/x) + 0.89*log(rhog/rhol) + 0.18*log(mul/mug).
    log_odds = (
        np.log1p(-x)
        - np.log(x)
        + 0.89 * (np.log(rhog) - np.log(rhol))
        + 0.18 * (np.log(mul) - np.log(mug))
    )
    # alpha = exp(-log(1 + exp(log_odds))).
    expected = np.exp(-np.logaddexp(0.0, log_odds))

    actual = Thom(x, rhol, rhog, mul, mug)
    assert 0.0 < actual < 1.0
    assert actual == pytest.approx(expected, rel=1e-13, abs=0.0)


@pytest.mark.parametrize("density_scale", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("viscosity_scale", [0.001, 1.0, 1000.0])
def test_thom_common_property_scaling(density_scale, viscosity_scale):
    # Common factors cancel in both ratios: rhog/rhol = 10^-2, mul/mug = 10^2.
    # At x = 0.125, alpha = 1 / (1 + 7 * 10^(-1.78 + 0.36)).
    expected = 1.0 / (1.0 + 7.0 * 10.0**-1.42)
    actual = Thom(
        x=0.125,
        rhol=900.0 * density_scale,
        rhog=9.0 * density_scale,
        mul=1.5e-3 * viscosity_scale,
        mug=1.5e-5 * viscosity_scale,
    )
    assert actual == pytest.approx(expected, rel=1e-13, abs=0.0)
