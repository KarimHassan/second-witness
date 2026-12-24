import numpy as np
import pytest

from fluids.geometry import A_multiple_hole_cylinder


def test_documented_example():
    # pi*0.01*0.1 + 2*pi*0.01**2/4 + (pi*0.005*0.1 - 2*pi*0.005**2/4)
    # = pi*(0.001 + 0.00005 + 0.0005 - 0.0000125) = 0.0015375*pi
    result = A_multiple_hole_cylinder(0.01, 0.1, [(0.005, 1)])
    assert result == pytest.approx(0.0015375 * np.pi, rel=1e-12)
    assert result == pytest.approx(0.004830198704894308, rel=1e-12)


def test_no_holes_is_solid_cylinder():
    # pi*2*3 + 2*pi*2**2/4 = 6*pi + 2*pi = 8*pi
    assert A_multiple_hole_cylinder(2.0, 3.0, []) == pytest.approx(8.0 * np.pi, rel=1e-12)


def test_single_concentric_hole():
    # outside: pi*3*5 + 2*pi*9/4 = 19.5*pi
    # hole: pi*1*5 - 2*pi*1/4 = 4.5*pi
    # total: 24*pi
    result = A_multiple_hole_cylinder(3.0, 5.0, [(1.0, 1)])
    assert result == pytest.approx(24.0 * np.pi, rel=1e-12)


def test_count_multiplies_hole_contribution():
    # outside: 19.5*pi; each hole: pi*0.5*5 - 2*pi*0.25/4 = 2.375*pi
    # total: 19.5*pi + 3*2.375*pi = 26.625*pi
    result = A_multiple_hole_cylinder(3.0, 5.0, [(0.5, 3)])
    assert result == pytest.approx(26.625 * np.pi, rel=1e-12)


def test_multiple_hole_sizes():
    # outside: pi*2*3 + 2*pi*4/4 = 8*pi
    # 0.5 holes: 2*(1.5*pi - 0.125*pi) = 2.75*pi
    # 0.25 holes: 4*(0.75*pi - 0.03125*pi) = 2.875*pi
    # total: 13.625*pi
    result = A_multiple_hole_cylinder(2.0, 3.0, [(0.5, 2), (0.25, 4)])
    assert result == pytest.approx(13.625 * np.pi, rel=1e-12)


def test_hole_order_does_not_matter():
    # Same terms as test_multiple_hole_sizes, summed in reverse: 13.625*pi
    result = A_multiple_hole_cylinder(2.0, 3.0, [(0.25, 4), (0.5, 2)])
    assert result == pytest.approx(13.625 * np.pi, rel=1e-12)


def test_repeated_entries_equal_combined_count():
    # 19.5*pi + (1 + 2)*2.375*pi = 26.625*pi
    result = A_multiple_hole_cylinder(3.0, 5.0, [(0.5, 1), (0.5, 2)])
    assert result == pytest.approx(26.625 * np.pi, rel=1e-12)


def test_zero_count_adds_nothing():
    # 19.5*pi + 0*2.375*pi = 19.5*pi
    result = A_multiple_hole_cylinder(3.0, 5.0, [(0.5, 0)])
    assert result == pytest.approx(19.5 * np.pi, rel=1e-12)


def test_short_cylinder_hole_reduces_area():
    # outside: pi*4*0.1 + 2*pi*16/4 = 8.4*pi
    # hole: pi*2*0.1 - 2*pi*4/4 = -1.8*pi
    # total: 6.6*pi
    result = A_multiple_hole_cylinder(4.0, 0.1, [(2.0, 1)])
    assert result == pytest.approx(6.6 * np.pi, rel=1e-12)


# NOT SETTLED: The text says holes are perpendicular to the cylinder axis, but the equation (hole length L, openings removed from both end caps) describes holes parallel to the axis, which is what these tests assume; should the text say "parallel", or is a different formula intended for perpendicular holes?
