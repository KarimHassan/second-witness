import numpy as np
import pytest
from pyscf import gto
from pyscf.lo.orth import project_to_atomic_orbitals


def s_shell(exp):
    return [0, [exp, 1.0]]


def p_shell(exp):
    return [1, [exp, 1.0]]


def atom(symbol, basis, **kwargs):
    spin = gto.charge(symbol) % 2
    return gto.M(atom=f"{symbol} 0 0 0", basis={symbol: basis}, spin=spin, verbose=0, **kwargs)


# Normalized primitives on one center with angular momentum l:
# <a|b> = (2*sqrt(a*b)/(a+b)) ** (l + 3/2)


def test_single_s_primitive():
    mol = atom("H", [s_shell(1.0)])
    c = project_to_atomic_orbitals(mol, {"H": [s_shell(0.5)]})
    # S = 1, so c = <1.0|0.5> = (2*sqrt(0.5)/1.5)**1.5 = 0.942809**1.5 = 0.915452
    assert c.shape == (1, 1)
    np.testing.assert_allclose(c, [[0.915452]], atol=1e-6)


def test_nonorthogonal_basis_uses_metric():
    mol = atom("H", [s_shell(2.0), s_shell(0.5)])
    c = project_to_atomic_orbitals(mol, {"H": [s_shell(1.0)]})
    # <2|1> = <0.5|1> = 0.942809**1.5 = 0.915452
    # <2|0.5> = (2*1/2.5)**1.5 = 0.8**1.5 = 0.715542
    # by symmetry c1 = c2 = 0.915452 / (1 + 0.715542) = 0.533623
    np.testing.assert_allclose(c, [[0.533623], [0.533623]], atol=1e-6)


def test_function_inside_span_is_reproduced():
    mol = atom("H", [s_shell(2.0), s_shell(0.5)])
    c = project_to_atomic_orbitals(mol, {"H": [s_shell(0.5)]})
    # the reference equals the second basis function: c = (0, 1)
    np.testing.assert_allclose(c, [[0.0], [1.0]], atol=1e-10)


def test_contracted_reference_inside_span():
    mol = atom("H", [s_shell(2.0), s_shell(0.5)])
    ref = {"H": [[0, [2.0, 0.6], [0.5, 0.4]]]}
    c = project_to_atomic_orbitals(mol, ref)
    # norm**2 = 0.6**2 + 0.4**2 + 2*0.6*0.4*0.715542 = 0.52 + 0.343460 = 0.863460
    # norm = 0.929226; c = (0.6, 0.4)/0.929226 = (0.645699, 0.430466)
    np.testing.assert_allclose(c, [[0.645699], [0.430466]], atol=1e-6)


def test_p_shell():
    mol = atom("H", [p_shell(1.0)])
    c = project_to_atomic_orbitals(mol, {"H": [p_shell(0.5)]})
    # <p 1.0|p 0.5> = 0.942809**2.5 = 0.915452*0.942809 = 0.863097
    np.testing.assert_allclose(c, 0.863097 * np.eye(3), atol=1e-6)


def test_angular_momentum_absent_from_basis_projects_to_zero():
    mol = atom("H", [s_shell(1.0)])
    c = project_to_atomic_orbitals(mol, {"H": [s_shell(1.0), p_shell(1.0)]})
    # s overlaps itself by 1; p is orthogonal to s by parity
    assert c.shape == (1, 4)
    np.testing.assert_allclose(c, [[1.0, 0.0, 0.0, 0.0]], atol=1e-10)


def test_cartesian_basis():
    mol = atom("He", [p_shell(1.0), [2, [1.0, 1.0]]], cart=True)
    c = project_to_atomic_orbitals(mol, {"He": [p_shell(0.5)]})
    # 3 p + 6 cartesian d functions = 9 rows; p-p overlap is
    # 0.942809**2.5 = 0.863097; d is orthogonal to p by parity
    expected = np.zeros((9, 3))
    expected[:3] = 0.863097 * np.eye(3)
    assert c.shape == (9, 3)
    np.testing.assert_allclose(c, expected, atol=1e-6)


@pytest.mark.parametrize("symbol", ["He", "Ne"])
def test_named_reference_on_single_atom(symbol):
    mol = gto.M(atom=f"{symbol} 0 0 0", basis="cc-pvdz", verbose=0)
    ref = gto.M(atom=f"{symbol} 0 0 0", basis="sto-3g", verbose=0)
    c = project_to_atomic_orbitals(mol, "sto-3g")
    # c = S_bas^-1 <bas|ref>
    expected = np.linalg.solve(
        mol.intor("int1e_ovlp"), gto.intor_cross("int1e_ovlp", mol, ref)
    )
    assert c.shape == (mol.nao_nr(), ref.nao_nr())
    np.testing.assert_allclose(c, expected, atol=1e-8)


def test_same_named_basis_gives_identity_for_molecule():
    mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
                basis="sto-3g", verbose=0)
    c = project_to_atomic_orbitals(mol, "sto-3g")
    # every reference function is a basis function: 5 (O) + 1 + 1 = 7
    np.testing.assert_allclose(c, np.eye(7), atol=1e-8)


def test_molecule_columns_follow_atom_order():
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr",
                basis={"H": [s_shell(2.0), s_shell(0.5)]}, verbose=0)
    c = project_to_atomic_orbitals(mol, {"H": [s_shell(0.5)]})
    # each reference function is basis function 1 (atom 1) or 3 (atom 2)
    expected = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], dtype=float)
    np.testing.assert_allclose(c, expected, atol=1e-8)


def test_dict_reference_with_two_elements():
    mol = gto.M(atom="He 0 0 0; H 0 0 1.5", charge=1,
                basis={"He": [s_shell(3.0), s_shell(0.8)],
                       "H": [s_shell(1.2), s_shell(0.3)]}, verbose=0)
    ref = {"He": [s_shell(3.0)], "H": [s_shell(0.3)]}
    c = project_to_atomic_orbitals(mol, ref)
    # He reference is basis function 0; H reference is basis function 3
    expected = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=float)
    np.testing.assert_allclose(c, expected, atol=1e-8)


# LOOKS WRONG: "projected AO = |bas><bas|ANO>" omits the metric; I would expect |bas> S^-1 <bas|ANO>, because |bas><bas| is not a projector for a non-orthogonal basis.
# NOT SETTLED: projection space in a molecule. Is each atom's reference function projected onto only that atom's basis functions, or onto the whole molecular basis?
# NOT SETTLED: atoms with an ECP. Should reference functions for the core electrons replaced by the ECP be left out of the result?
