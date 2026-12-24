# generated: haiku / code-visible / haaland-digits
"""Pytest checks for fluids.friction.Haaland against Haaland (1983).

Reference: 1/sqrt(f) = -1.8 * log10[(eD/3.7)**1.11 + 6.9/Re].
The current implementation uses 9.6/Re inside the logarithm, so the
reference-formula and docstring-example tests are expected to fail until
that constant is corrected to 6.9. The docstring value 0.018265053014793857
matches the 6.9 constant.
"""
import math

import numpy as np
import pytest

from fluids.friction import Haaland


RE_GRID = np.logspace(np.log10(4e3), 8, 9)
ERD_GRID = np.logspace(-6, np.log10(5e-2), 7)


def _haaland_reference(Re, eD):
    inner = (eD / 3.7) ** 1.11 + 6.9 / Re
    return (-1.8 * math.log10(inner)) ** -2


def _colebrook_reference(Re, eD):
    f = 0.02
    for _ in range(200):
        inv_sqrt_f = -2.0 * math.log10(eD / 3.7 + 2.51 / (Re * math.sqrt(f)))
        f = 1.0 / inv_sqrt_f ** 2
    return f


def test_docstring_example_value():
    assert Haaland(1E5, 1E-4) == pytest.approx(0.018265053014793857, rel=1e-9)


def test_matches_reference_formula_on_grid():
    for Re in RE_GRID:
        for eD in ERD_GRID:
            got = Haaland(float(Re), float(eD))
            expected = _haaland_reference(float(Re), float(eD))
            assert got == pytest.approx(expected, rel=1e-12), (Re, eD)


def test_matches_reference_formula_smooth_pipe():
    for Re in RE_GRID:
        got = Haaland(float(Re), 0.0)
        expected = _haaland_reference(float(Re), 0.0)
        assert got == pytest.approx(expected, rel=1e-12), Re


def test_matches_reference_at_range_corners():
    assert Haaland(4e3, 5e-2) == pytest.approx(
        _haaland_reference(4e3, 5e-2), rel=1e-12)
    assert Haaland(1e8, 1e-6) == pytest.approx(
        _haaland_reference(1e8, 1e-6), rel=1e-12)


def test_agrees_with_colebrook_within_two_percent():
    # Haaland is stated to be within about 1.5% of Colebrook in this range.
    for Re in RE_GRID:
        for eD in ERD_GRID:
            got = Haaland(float(Re), float(eD))
            ref = _colebrook_reference(float(Re), float(eD))
            assert got == pytest.approx(ref, rel=0.02), (Re, eD)


def test_increases_with_relative_roughness():
    Re = 1e5
    eDs = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2]
    values = [Haaland(Re, eD) for eD in eDs]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_decreases_with_reynolds_number():
    eD = 1e-4
    Res = [4e3, 1e4, 1e5, 1e6, 1e7, 1e8]
    values = [Haaland(Re, eD) for Re in Res]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_returns_positive_finite_float():
    for Re in RE_GRID:
        for eD in ERD_GRID:
            value = Haaland(float(Re), float(eD))
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert value > 0.0
