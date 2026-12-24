import numpy as np
import pytest

from fluids.geometry import A_multiple_hole_cylinder

PI = np.pi


def test_docstring_example():
    # pi*0.01*0.1 + 2*pi*0.01**2/4 + (pi*0.005*0.1 - 2*pi*0.005**2/4)
    # = pi*(0.001 + 0.00005 + 0.0005 - 0.0000125) = 0.0015375*pi
    result = A_multiple_hole_cylinder(0.01, 0.1, [(0.005, 1)])
    assert result == pytest.approx(0.0015375 * PI, rel=1e-12)
    assert result == pytest.approx(0.004830198704894308, rel=1e-12)


def test_no_holes_is_solid_cylinder_area():
    # pi*2*3 + 2*pi*2**2/4 = 6*pi + 2*pi = 8*pi
    assert A_multiple_hole_cylinder(2.0, 3.0, []) == pytest.approx(8 * PI, rel=1e-12)


def test_single_hole():
    # outer: pi*4*10 + 2*pi*4**2/4 = 48*pi
    # hole: pi*2*10 - 2*pi*2**2/4 = 18*pi
    # total: 66*pi
    result = A_multiple_hole_cylinder(4.0, 10.0, [(2.0, 1)])
    assert result == pytest.approx(66 * PI, rel=1e-12)


def test_count_multiplies_hole_contribution():
    # outer: pi*10*5 + 2*pi*10**2/4 = 100*pi
    # holes: 3*(pi*2*5 - 2*pi*2**2/4) = 3*8*pi = 24*pi
    # total: 124*pi
    result = A_multiple_hole_cylinder(10.0, 5.0, [(2.0, 3)])
    assert result == pytest.approx(124 * PI, rel=1e-12)


def test_multiple_hole_sizes():
    # outer: pi*10*4 + 2*pi*10**2/4 = 90*pi
    # D=1, n=2: 2*(pi*1*4 - 2*pi*1/4) = 7*pi
    # D=3, n=1: pi*3*4 - 2*pi*9/4 = 7.5*pi
    # total: 104.5*pi
    result = A_multiple_hole_cylinder(10.0, 4.0, [(1.0, 2), (3.0, 1)])
    assert result == pytest.approx(104.5 * PI, rel=1e-12)


def test_short_cylinder_hole_reduces_area():
    # outer: pi*10*1 + 2*pi*10**2/4 = 60*pi
    # hole: pi*4*1 - 2*pi*4**2/4 = -4*pi
    # total: 56*pi
    result = A_multiple_hole_cylinder(10.0, 1.0, [(4.0, 1)])
    assert result == pytest.approx(56 * PI, rel=1e-12)


def test_hole_with_length_half_diameter_leaves_area_unchanged():
    # outer: pi*10*2 + 2*pi*10**2/4 = 70*pi
    # holes: 2*(pi*4*2 - 2*pi*4**2/4) = 2*(8*pi - 8*pi) = 0
    result = A_multiple_hole_cylinder(10.0, 2.0, [(4.0, 2)])
    assert result == pytest.approx(70 * PI, rel=1e-12)


def test_zero_count_contributes_nothing():
    # outer: pi*2*3 + 2*pi*2**2/4 = 8*pi; holes: 0*(...) = 0
    result = A_multiple_hole_cylinder(2.0, 3.0, [(0.5, 0)])
    assert result == pytest.approx(8 * PI, rel=1e-12)


def test_split_entries_and_order_do_not_matter():
    # outer: 90*pi (Do=10, L=4)
    # D=1, n=2: 7*pi; D=3, n=1: 7.5*pi; total: 104.5*pi
    result = A_multiple_hole_cylinder(10.0, 4.0, [(3.0, 1), (1.0, 1), (1.0, 1)])
    assert result == pytest.approx(104.5 * PI, rel=1e-12)


def test_area_scales_with_length_squared():
    # base: 66*pi (Do=4, L=10, one D=2 hole); all lengths *0.001 -> 66e-6*pi
    result = A_multiple_hole_cylinder(0.004, 0.01, [(0.002, 1)])
    assert result == pytest.approx(66e-6 * PI, rel=1e-12)


# NOT SETTLED: The text says holes must be perpendicular to the cylinder's axis, but the equation (bore area pi*Di*L, openings removed from both end faces) describes holes parallel to it; I would expect "parallel", so is that wording wrong?
# NOT SETTLED: The displayed sum has no count factor although `holes` supplies (diameter, count) pairs; these tests assume each term is multiplied by its count, so should the equation read sum of n_i*(pi*D_i*L - 2*pi*D_i^2/4)?
