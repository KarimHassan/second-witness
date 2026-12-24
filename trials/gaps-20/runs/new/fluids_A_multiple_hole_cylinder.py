import numpy as np
import pytest

from fluids.geometry import A_multiple_hole_cylinder


def approx(value):
    return pytest.approx(value, rel=1e-12, abs=0)


def test_documented_example():
    # pi*(0.01*0.1 + 2*0.01**2/4 + 0.005*0.1 - 2*0.005**2/4)
    # = pi*(0.001 + 0.00005 + 0.0005 - 0.0000125) = 0.0015375*pi
    result = A_multiple_hole_cylinder(0.01, 0.1, [(0.005, 1)])
    assert result == approx(0.0015375 * np.pi)
    assert result == approx(0.004830198704894308)


def test_no_holes_is_solid_cylinder():
    # pi*2*3 + 2*pi*2**2/4 = 6*pi + 2*pi = 8*pi
    assert A_multiple_hole_cylinder(2.0, 3.0, []) == approx(8.0 * np.pi)


def test_single_hole():
    # outer: pi*10*5 + 2*pi*100/4 = 100*pi
    # hole: pi*1*5 - 2*pi*1/4 = 4.5*pi
    # total: 104.5*pi
    assert A_multiple_hole_cylinder(10.0, 5.0, [(1.0, 1)]) == approx(104.5 * np.pi)


def test_count_multiplies_hole_contribution():
    # outer: 100*pi; holes: 3*4.5*pi = 13.5*pi; total: 113.5*pi
    assert A_multiple_hole_cylinder(10.0, 5.0, [(1.0, 3)]) == approx(113.5 * np.pi)


def test_several_hole_sizes():
    # outer: pi*10*4 + 2*pi*100/4 = 90*pi
    # d=1: 2*(4*pi - 0.5*pi) = 7*pi
    # d=2: 3*(8*pi - 2*pi) = 18*pi
    # total: 115*pi
    result = A_multiple_hole_cylinder(10.0, 4.0, [(1.0, 2), (2.0, 3)])
    assert result == approx(115.0 * np.pi)


def test_hole_order_does_not_matter():
    # Same holes as above, reversed: 115*pi
    result = A_multiple_hole_cylinder(10.0, 4.0, [(2.0, 3), (1.0, 2)])
    assert result == approx(115.0 * np.pi)


def test_repeated_entries_match_combined_count():
    # outer: 90*pi; (1 + 1) holes of d=1: 2*3.5*pi = 7*pi; total: 97*pi
    split = A_multiple_hole_cylinder(10.0, 4.0, [(1.0, 1), (1.0, 1)])
    combined = A_multiple_hole_cylinder(10.0, 4.0, [(1.0, 2)])
    assert split == approx(97.0 * np.pi)
    assert combined == approx(97.0 * np.pi)


def test_short_cylinder_hole_reduces_area():
    # outer: pi*10*0.5 + 2*pi*100/4 = 55*pi
    # hole: pi*4*0.5 - 2*pi*16/4 = -6*pi
    # total: 49*pi
    assert A_multiple_hole_cylinder(10.0, 0.5, [(4.0, 1)]) == approx(49.0 * np.pi)


def test_area_scales_with_length_squared():
    # Base case is 115*pi; all lengths times 0.01 gives 115*pi*1e-4
    result = A_multiple_hole_cylinder(0.1, 0.04, [(0.01, 2), (0.02, 3)])
    assert result == approx(115.0e-4 * np.pi)


# LOOKS WRONG: "holes ... must be perpendicular to the axis of the cylinder", I would expect "parallel to the axis", because the terms pi*D_i*L and -2*pi*D_i**2/4 describe holes running axially through the full length L and opening on both end faces.
# LOOKS WRONG: the equation sums (pi*D_i*L - 2*pi*D_i**2/4) with no count factor, I would expect each term to be multiplied by n_i (with i running over the (diameter, count) pairs), because `holes` supplies a count for each size.
# LOOKS WRONG: "Holes may be of different shapes", I would expect "different sizes", because each hole is described only by a diameter and the equation treats every hole as circular.
# LOOKS WRONG: "if the number of cylinders added is physically impossible", I would expect "number of holes", because there is only one cylinder and the counts refer to holes.
