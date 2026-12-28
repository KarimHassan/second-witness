import numpy as np
import pytest
from pyscf import gto
from pyscf.lo.orth import project_to_atomic_orbitals


def s_ovlp(a, b):
    # Overlap of normalized s Gaussians: (2*sqrt(a*b)/(a+b))**(3/2)
    return (2 * np.sqrt(a * b) / (a + b)) ** 1.5


def p_ovlp(a, b):
    # Overlap of normalized p Gaussians of the same m: (2*sqrt(a*b)/(a+b))**(5/2)
    return (2 * np.sqrt(a * b) / (a + b)) ** 2.5


def h_atom(basis):
    return gto.M(atom="H 0 0 0", basis={"H": basis}, spin=1, verbose=0)


def test_single_s_function_projection_value():
    mol = h_atom([[0, [1.0, 1.0]]])
    c = project_to_atomic_orbitals(mol, {"H": [[0, [2.0, 1.0]]]})
    # <bas|bas> = 1, so C = <bas|ref> = (2*sqrt(2)/3)**1.5 = 0.915452
    assert np.shape(c) == (1, 1)
    np.testing.assert_allclose(c, [[0.915452]], atol=1e-5)


def test_s_and_p_projection_values():
    mol = h_atom([[0, [1.0, 1.0]], [1, [1.0, 1.0]]])
    ref = {"H": [[0, [2.0, 1.0]], [1, [2.0, 1.0]]]}
    c = project_to_atomic_orbitals(mol, ref)
    # s: (2*sqrt(2)/3)**1.5 = 0.915452
    # p: (2*sqrt(2)/3)**2.5 = 0.915452 * 0.942809 = 0.863097
    # different angular momenta do not overlap on one centre
    expected = np.diag([s_ovlp(1.0, 2.0)] + [p_ovlp(1.0, 2.0)] * 3)
    np.testing.assert_allclose(c, expected, atol=1e-8)


def test_nonorthogonal_basis_uses_inverse_overlap():
    a1, a2 = 1.0, 0.25
    b1, b2 = 2.0, 0.5
    mol = h_atom([[0, [a1, 1.0]], [0, [a2, 1.0]]])
    ref = {"H": [[0, [b1, 1.0]], [0, [b2, 1.0]]]}
    c = project_to_atomic_orbitals(mol, ref)
    # |bas><bas|ref> in the nonorthogonal basis: C = S^-1 <bas|ref>
    # S = [[1, s], [s, 1]], s = s_ovlp(1, 0.25) = 0.8**1.5 = 0.715542
    s = s_ovlp(a1, a2)
    cross = np.array([[s_ovlp(a1, b1), s_ovlp(a1, b2)],
                      [s_ovlp(a2, b1), s_ovlp(a2, b2)]])
    # S^-1 = [[1, -s], [-s, 1]] / (1 - s**2)
    sinv = np.array([[1.0, -s], [-s, 1.0]]) / (1 - s**2)
    np.testing.assert_allclose(c, sinv.dot(cross), atol=1e-8)


def test_reference_inside_basis_is_reproduced():
    mol = h_atom([[0, [1.0, 1.0]], [0, [0.25, 1.0]]])
    ref = {"H": [[0, [1.0, 0.5], [0.25, 0.5]], [0, [0.25, 1.0]]]}
    c = project_to_atomic_orbitals(mol, ref)
    # norm**2 of first contraction = 0.25 + 0.25 + 2*0.25*0.715542 = 0.857771
    # coefficient = 0.5 / sqrt(0.857771) = 0.539863
    # second reference function is the second basis function: (0, 1)
    expected = [[0.539863, 0.0],
                [0.539863, 1.0]]
    np.testing.assert_allclose(c, expected, atol=1e-5)


@pytest.mark.parametrize("name", ["sto-3g", "6-31g"])
def test_named_reference_equal_to_basis_gives_identity(name):
    mol = gto.M(atom="He 0 0 0", basis=name, verbose=0)
    c = project_to_atomic_orbitals(mol, name)
    # P|bas> = |bas>, so C = S^-1 S = identity
    np.testing.assert_allclose(c, np.eye(mol.nao_nr()), atol=1e-8)


def test_molecule_reference_equal_to_basis_gives_identity():
    basis = {"H": [[0, [1.0, 1.0]], [0, [0.25, 1.0]]]}
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis=basis, verbose=0)
    c = project_to_atomic_orbitals(mol, basis)
    # every reference function is already in the basis: C = identity (4 x 4)
    np.testing.assert_allclose(c, np.eye(4), atol=1e-8)


def test_projected_norm_follows_projector():
    mol = h_atom([[0, [1.0, 1.0]]])
    c = np.asarray(project_to_atomic_orbitals(mol, {"H": [[0, [4.0, 1.0]]]}))
    s = mol.intor("int1e_ovlp")
    # C = (2*sqrt(4)/5)**1.5 = 0.8**1.5 = 0.715542
    # norm**2 = C**2 = 0.8**3 = 0.512 (the formula has no renormalization)
    np.testing.assert_allclose(c.T.dot(s).dot(c), [[0.512]], atol=1e-8)


# NOT SETTLED: whether <bas| spans all AOs of the molecule or only those on the same atom as each reference function, which gives different results for overlapping atoms; which is intended?
# NOT SETTLED: when the reference and molecular bases have different numbers of shells for an atom and angular momentum, which columns are returned (all reference functions, or one per molecular AO, and filled how)?
