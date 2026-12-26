import math

import numpy as np
import pytest

from gstools.tools.special import confidence_scaling

# A central (two-sided) interval mean +/- s * std of a normal distribution
# has coverage per = erf(s / sqrt(2)), so s = sqrt(2) * erfinv(per).


def test_default_is_95_percent():
    # sqrt(2) * erfinv(0.95) = Phi^-1((1 + 0.95) / 2) = Phi^-1(0.975)
    # = 1.959963984540054
    assert confidence_scaling() == pytest.approx(1.959963984540054, rel=1e-10)


@pytest.mark.parametrize(
    "per, expected",
    [
        # Phi^-1((1 + 0.5) / 2) = Phi^-1(0.75) = 0.6744897501960817
        (0.5, 0.6744897501960817),
        # Phi^-1((1 + 0.8) / 2) = Phi^-1(0.90) = 1.2815515655446004
        (0.8, 1.2815515655446004),
        # Phi^-1((1 + 0.9) / 2) = Phi^-1(0.95) = 1.6448536269514722
        (0.9, 1.6448536269514722),
        # Phi^-1((1 + 0.95) / 2) = Phi^-1(0.975) = 1.959963984540054
        (0.95, 1.959963984540054),
        # Phi^-1((1 + 0.99) / 2) = Phi^-1(0.995) = 2.5758293035489004
        (0.99, 2.5758293035489004),
        # Phi^-1((1 + 0.999) / 2) = Phi^-1(0.9995) = 3.2905267314919255
        (0.999, 3.2905267314919255),
    ],
)
def test_known_normal_quantiles(per, expected):
    assert confidence_scaling(per) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("sigmas", [1.0, 2.0, 3.0])
def test_sigma_rule(sigmas):
    # coverage of +/- k std = erf(k / sqrt(2)):
    # k=1: 0.682689..., k=2: 0.954499..., k=3: 0.997300...
    per = math.erf(sigmas / math.sqrt(2.0))
    assert confidence_scaling(per) == pytest.approx(sigmas, rel=1e-9)


@pytest.mark.parametrize("per", [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
def test_scaled_interval_has_requested_coverage(per):
    scale = confidence_scaling(per)
    # P(|Z| <= scale) = erf(scale / sqrt(2)) must equal per
    assert math.erf(scale / math.sqrt(2.0)) == pytest.approx(per, rel=1e-9)


def test_scale_increases_with_confidence_level():
    levels = np.linspace(0.05, 0.99, 20)
    scales = np.array([confidence_scaling(p) for p in levels])
    assert np.all(scales > 0)
    assert np.all(np.diff(scales) > 0)


def test_returns_float():
    assert isinstance(confidence_scaling(0.9), float)
