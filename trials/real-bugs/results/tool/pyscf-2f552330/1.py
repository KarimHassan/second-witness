import numpy as np
import pytest

from pyscf.pbc import gto
from pyscf.pbc.gto.eval_gto import get_lattice_Ls


CUBIC = np.eye(3) * 4.0
TRICLINIC = np.array([[4.0, 0.0, 0.0],
                      [1.0, 4.5, 0.0],
                      [0.5, 0.7, 5.0]])


def make_cell(a=CUBIC, unit="B", atom="He 0 0 0"):
    cell = gto.Cell()
    cell.a = a
    cell.atom = atom
    cell.unit = unit
    cell.basis = "sto-3g"
    cell.verbose = 0
    cell.build()
    return cell


def coefficients(cell, Ls):
    """Integer n such that Ls = n . a, with a in Bohr (rows are lattice vectors)."""
    n = np.asarray(Ls) @ np.linalg.inv(cell.lattice_vectors())
    np.testing.assert_allclose(n, np.rint(n), atol=1e-8)
    return [tuple(int(x) for x in row) for row in np.rint(n)]


def points_within(cell, rcut, dimension):
    """Brute-force set of n with |n . a| < rcut in the periodic directions."""
    a = cell.lattice_vectors()
    ranges = [range(-8, 9) if i < dimension else range(1) for i in range(3)]
    return {(i, j, k)
            for i in ranges[0] for j in ranges[1] for k in ranges[2]
            if np.linalg.norm(np.dot([i, j, k], a)) < rcut}


def test_default_call_returns_lattice_vectors_with_origin():
    cell = make_cell()
    Ls = get_lattice_Ls(cell)
    assert Ls.ndim == 2
    assert Ls.shape[1] == 3
    assert (0, 0, 0) in coefficients(cell, Ls)


@pytest.mark.parametrize("discard", [True, False])
def test_vectors_are_unique(discard):
    cell = make_cell(TRICLINIC)
    n = coefficients(cell, get_lattice_Ls(cell, rcut=10.0, discard=discard))
    assert len(n) == len(set(n))


@pytest.mark.parametrize("discard", [True, False])
def test_cubic_sum_covers_all_points_inside_rcut(discard):
    cell = make_cell()
    n = set(coefficients(cell, get_lattice_Ls(cell, rcut=9.0, discard=discard)))
    expected = points_within(cell, 9.0, 3)
    # 4*|n| < 9  =>  |n|^2 < 5.0625, so |n|^2 = 0,1,2,3,4,5
    # number of points: 1 + 6 + 12 + 8 + 6 + 24 = 57
    assert len(expected) == 57
    assert expected <= n


@pytest.mark.parametrize("discard", [True, False])
def test_triclinic_sum_covers_all_points_inside_rcut(discard):
    cell = make_cell(TRICLINIC)
    n = set(coefficients(cell, get_lattice_Ls(cell, rcut=11.0, discard=discard)))
    # expected set: direct enumeration of |n1*a1 + n2*a2 + n3*a3| < 11
    assert points_within(cell, 11.0, 3) <= n


def test_angstrom_input_gives_vectors_of_the_bohr_lattice():
    cell = make_cell(np.eye(3) * 2.0, unit="A")
    # a = 2 Angstrom = 2 / 0.529177... = 3.7795 Bohr
    n = set(coefficients(cell, get_lattice_Ls(cell, rcut=5.0)))
    # nearest neighbors at 3.7795 Bohr < 5
    assert {(1, 0, 0), (-1, 0, 0), (0, 1, 0),
            (0, -1, 0), (0, 0, 1), (0, 0, -1)} <= n


def test_dimension_zero_gives_only_origin():
    cell = make_cell()
    Ls = get_lattice_Ls(cell, rcut=9.0, dimension=0)
    # no periodic direction, so the lattice sum is the home cell alone
    np.testing.assert_allclose(Ls, np.zeros((1, 3)), atol=1e-12)


@pytest.mark.parametrize("dimension, count", [
    (1, 5),   # 4*|n1| < 9  =>  n1 = -2..2
    (2, 21),  # n1^2+n2^2 = 0,1,2,4,5  =>  1 + 4 + 4 + 4 + 8
])
def test_low_dimension_sums_only_periodic_directions(dimension, count):
    cell = make_cell()
    Ls = get_lattice_Ls(cell, rcut=9.0, dimension=dimension)
    n = set(coefficients(cell, Ls))
    expected = points_within(cell, 9.0, dimension)
    assert len(expected) == count
    assert expected <= n
    assert all(all(x == 0 for x in row[dimension:]) for row in n)


def test_discard_only_removes_vectors():
    cell = make_cell(TRICLINIC, atom="He 0 0 0; He 1.5 1.0 2.0")
    kept = set(coefficients(cell, get_lattice_Ls(cell, rcut=8.0, discard=True)))
    full = set(coefficients(cell, get_lattice_Ls(cell, rcut=8.0, discard=False)))
    assert kept <= full


def test_larger_rcut_does_not_lose_vectors():
    cell = make_cell(TRICLINIC)
    small = set(coefficients(cell, get_lattice_Ls(cell, rcut=6.0)))
    large = set(coefficients(cell, get_lattice_Ls(cell, rcut=12.0)))
    assert small <= large


# NOT SETTLED: nimgs has no stated meaning; is it the number of images on each side per direction, and does it override or combine with rcut and discard?
# NOT SETTLED: the default for dimension is not stated; for a cell with cell.dimension = 2, does None mean summing over two directions or all three?
