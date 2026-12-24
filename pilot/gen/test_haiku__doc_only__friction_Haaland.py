# generated: haiku / doc-only / friction.Haaland
import math

import numpy as np
import pytest

from fluids.friction import Haaland


def _reference(Re, eD):
    # Direct transcription of the documented equation:
    # f = (-1.8 * log10((eD/3.7)^1.11 + 6.9/Re))^-2
    inner = (eD / 3.7) ** 1.11 + 6.9 / Re
    return (-1.8 * math.log10(inner)) ** -2


def test_docstring_anchor_value():
    # Re = 1e5, eD = 1e-4
    # eD/3.7 = 2.7027e-5; ln(2.7027e-5) = -10.51868; *1.11 = -11.67574
    # exp(-11.67574) = 8.497e-6
    # 6.9/1e5 = 6.9e-5
    # sum = 7.7497e-5; log10 = -4.11050; *(-1.8) = 7.39890
    # 7.39890^-2 = 1/54.7438 = 0.0182651
    assert Haaland(1e5, 1e-4) == pytest.approx(0.0182651, rel=1e-4)


def test_hand_computed_point_re_1e4_eD_1e3():
    # Re = 1e4, eD = 1e-3
    # eD/3.7 = 2.7027e-4 = 1/3700; ln(1/3700) = -8.21609; *1.11 = -9.11986
    # exp(-9.11986) = 1.094653e-4
    # 6.9/1e4 = 6.9e-4
    # sum = 7.994653e-4; log10 = -3.097200; *(-1.8) = 5.574961
    # 5.574961^-2 = 1/31.08019 = 0.0321755 (approx 0.03218)
    assert Haaland(1e4, 1e-3) == pytest.approx(0.03218, rel=1e-3)


@pytest.mark.parametrize(
    "Re, eD",
    [
        (4e3, 1e-6),
        (1e5, 1e-4),
        (1e6, 1e-3),
        (1e8, 5e-2),
        (2.5e4, 1e-5),
        (7e7, 2e-2),
    ],
)
def test_matches_documented_equation(Re, eD):
    assert Haaland(Re, eD) == pytest.approx(_reference(Re, eD), rel=1e-10)


def test_returns_positive_finite_over_documented_range():
    Re_vals = np.logspace(np.log10(4e3), 8, 40)
    eD_vals = np.logspace(-6, np.log10(5e-2), 40)
    for Re in Re_vals:
        for eD in eD_vals:
            f = Haaland(float(Re), float(eD))
            assert math.isfinite(f)
            assert f > 0.0


def test_decreases_with_reynolds_number():
    # At fixed eD, increasing Re lowers the 6.9/Re term, so the log argument
    # shrinks toward (eD/3.7)^1.11 and the friction factor should fall.
    Re_vals = np.logspace(np.log10(4e3), 8, 30)
    values = [Haaland(float(Re), 1e-4) for Re in Re_vals]
    for a, b in zip(values, values[1:]):
        assert b < a


def test_increases_with_relative_roughness():
    eD_vals = np.logspace(-6, np.log10(5e-2), 30)
    values = [Haaland(1e5, float(eD)) for eD in eD_vals]
    for a, b in zip(values, values[1:]):
        assert b > a


def test_large_re_approaches_fully_rough_limit():
    # As Re -> infinity the 6.9/Re term vanishes, leaving
    # f = (-1.8 * log10((eD/3.7)^1.11))^-2.
    eD = 1e-2
    rough_limit = (-1.8 * math.log10((eD / 3.7) ** 1.11)) ** -2
    assert Haaland(1e12, eD) == pytest.approx(rough_limit, rel=1e-9)


def test_range_endpoints_are_finite_and_consistent():
    assert Haaland(4e3, 1e-6) == pytest.approx(_reference(4e3, 1e-6), rel=1e-10)
    assert Haaland(1e8, 5e-2) == pytest.approx(_reference(1e8, 5e-2), rel=1e-10)
