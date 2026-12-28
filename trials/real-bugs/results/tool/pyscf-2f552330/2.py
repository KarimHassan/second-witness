import numpy as np
import pytest

from pyscf.pbc import gto
from pyscf.pbc.gto.eval_gto import get_lattice_Ls

# Non-orthogonal lattice in Bohr, rows are lattice vectors, so that a
# row/column mix-up does not give integer coefficients.
A = np.array([[3.0, 0.0, 0.0],
              [1.0, 3.2, 0.0],
              [0.5, 0.7, 3.4]])


def make_cell():
    cell = gto.Cell()
    cell.unit = "B"
    cell.a = A
    cell.atom = "He 0 0 0"
    # Diffuse s function, exp(-0.3 r^2): neighbouring images overlap strongly
    cell.basis = {"He": [[0, (0.3, 1.0)]]}
    cell.verbose = 0
    cell.build()
    return cell


def coefficients(Ls):
    # L = n @ A  =>  n = L @ A^-1
    return np.asarray(Ls) @ np.linalg.inv(A)


def contains(Ls, vec):
    return bool(np.any(np.linalg.norm(np.asarray(Ls) - vec, axis=1) < 1e-8))


@pytest.mark.parametrize("kwargs", [{}, {"rcut": 8.0}, {"discard": False},
                                    {"nimgs": [1, 1, 1]}])
def test_returns_array_of_3d_vectors(kwargs):
    Ls = np.asarray(get_lattice_Ls(make_cell(), **kwargs))
    assert Ls.ndim == 2
    assert Ls.shape[1] == 3  # each lattice-sum vector has x, y, z
    assert Ls.shape[0] >= 1
    assert np.all(np.isfinite(Ls))


@pytest.mark.parametrize("kwargs", [{}, {"rcut": 8.0}, {"discard": False},
                                    {"nimgs": [1, 1, 1]}])
def test_vectors_are_integer_combinations_of_lattice_vectors(kwargs):
    n = coefficients(get_lattice_Ls(make_cell(), **kwargs))
    # L = n1*a1 + n2*a2 + n3*a3 with integer n
    np.testing.assert_allclose(n, np.rint(n), atol=1e-8)


@pytest.mark.parametrize("kwargs", [{}, {"rcut": 8.0}, {"discard": False},
                                    {"nimgs": [1, 1, 1]}])
def test_no_image_is_counted_twice(kwargs):
    n = np.rint(coefficients(get_lattice_Ls(make_cell(), **kwargs)))
    # a repeated (n1, n2, n3) would add the same image twice to the sum
    assert len(np.unique(n, axis=0)) == len(n)


@pytest.mark.parametrize("kwargs", [{}, {"rcut": 8.0}, {"discard": False}])
def test_home_cell_is_included(kwargs):
    Ls = get_lattice_Ls(make_cell(), **kwargs)
    # n = (0, 0, 0) gives L = (0, 0, 0)
    assert contains(Ls, np.zeros(3))


def test_default_sum_includes_nearest_images():
    Ls = get_lattice_Ls(make_cell())
    # |a1| = 3.0, |a2| = sqrt(1 + 10.24) = 3.35,
    # |a3| = sqrt(0.25 + 0.49 + 11.56) = 3.51 Bohr.
    # exp(-0.3 r^2) on neighbouring sites is far from negligible here.
    for a in A:
        assert contains(Ls, a)
        assert contains(Ls, -a)


@pytest.mark.parametrize("dimension", [1, 2])
def test_no_translation_along_nonperiodic_directions(dimension):
    Ls = get_lattice_Ls(make_cell(), dimension=dimension)
    n = coefficients(Ls)
    # only the first `dimension` lattice vectors are periodic, so the other n = 0
    np.testing.assert_allclose(n[:, dimension:], 0.0, atol=1e-8)
    for a in A[:dimension]:
        assert contains(Ls, a)
        assert contains(Ls, -a)


def test_zero_dimension_has_only_home_cell():
    Ls = np.asarray(get_lattice_Ls(make_cell(), dimension=0))
    # no periodic direction: the "sum" is the single vector (0, 0, 0)
    np.testing.assert_allclose(Ls, np.zeros((1, 3)), atol=1e-12)


# NOT SETTLED: nimgs and rcut have no stated definition or precedence; does nimgs count images per side of each axis, is rcut (in Bohr) a bound on |L| or on atom-image distance, and which wins if both are given?
# NOT SETTLED: discard has no stated criterion; which vectors does discard=True remove, measured from which reference point and with what threshold?
