import numpy as np
import pytest
from sympy import QQ, ZZ
from sympy.polys.matrices.sdm import SDM


def make(rows, shape, domain=ZZ):
    """Build an SDM from {row: {col: int}} using elements of the given domain."""
    elems = {i: {j: domain(v) for j, v in row.items()} for i, row in rows.items()}
    return SDM(elems, shape, domain)


def check(result, expected_rows, shape, domain=ZZ):
    assert isinstance(result, SDM)
    assert result.shape == shape
    assert result.domain == domain
    # SDM stores only nonzero elements, so compare the whole dictionary.
    assert dict(result) == expected_rows


def test_vstack_two_matrices_documented_example():
    A = make({0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}}, (2, 2))
    B = make({0: {0: 5, 1: 6}, 1: {0: 7, 1: 8}}, (2, 2))
    # rows of B are shifted by rows(A) = 2: 0 -> 2, 1 -> 3; shape (2+2, 2)
    expected = {0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}, 2: {0: 5, 1: 6}, 3: {0: 7, 1: 8}}
    check(A.vstack(B), expected, (4, 2))


def test_vstack_three_matrices_documented_example():
    A = make({0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}}, (2, 2))
    B = make({0: {0: 5, 1: 6}, 1: {0: 7, 1: 8}}, (2, 2))
    C = make({0: {0: 9, 1: 10}, 1: {0: 11, 1: 12}}, (2, 2))
    # offsets are 0, 2, 2+2 = 4; shape (2+2+2, 2)
    expected = {
        0: {0: 1, 1: 2}, 1: {0: 3, 1: 4},
        2: {0: 5, 1: 6}, 3: {0: 7, 1: 8},
        4: {0: 9, 1: 10}, 5: {0: 11, 1: 12},
    }
    check(A.vstack(B, C), expected, (6, 2))


def test_vstack_with_no_other_matrices():
    A = make({1: {2: 5}}, (2, 3))
    # nothing is appended, so the result equals A
    check(A.vstack(), {1: {2: 5}}, (2, 3))


def test_vstack_different_row_counts():
    A = make({0: {0: 1}}, (1, 3))
    B = make({0: {1: 2}, 2: {2: 3}}, (3, 3))
    C = make({1: {0: 4}}, (2, 3))
    # offsets: A 0, B 1, C 1+3 = 4
    # B rows 0, 2 -> 1, 3; C row 1 -> 5; shape (1+3+2, 3)
    expected = {0: {0: 1}, 1: {1: 2}, 3: {2: 3}, 5: {0: 4}}
    check(A.vstack(B, C), expected, (6, 3))


def test_vstack_offset_uses_shape_not_number_of_stored_rows():
    # A has 4 rows but stores only row 0
    A = make({0: {0: 1}}, (4, 2))
    B = make({0: {1: 2}}, (1, 2))
    # B row 0 -> 0 + 4 = 4; shape (4+1, 2)
    check(A.vstack(B), {0: {0: 1}, 4: {1: 2}}, (5, 2))


def test_vstack_zero_matrix_in_middle():
    A = make({0: {0: 1}}, (1, 2))
    Z = SDM.zeros((3, 2), ZZ)
    B = make({0: {1: 2}}, (1, 2))
    # B row 0 -> 0 + 1 + 3 = 4; shape (1+3+1, 2); zero rows are not stored
    check(A.vstack(Z, B), {0: {0: 1}, 4: {1: 2}}, (5, 2))


def test_vstack_all_zero_matrices():
    A = SDM.zeros((2, 3), ZZ)
    B = SDM.zeros((1, 3), ZZ)
    # shape (2+1, 3), no nonzero entries
    check(A.vstack(B), {}, (3, 3))


def test_vstack_zero_row_matrices():
    E = SDM.zeros((0, 2), ZZ)
    A = make({0: {1: 7}}, (1, 2))
    # zero-row blocks add 0 rows: 0+1+0 = 1, so row 0 stays at 0
    check(E.vstack(A, E), {0: {1: 7}}, (1, 2))


def test_vstack_rationals():
    A = SDM({0: {1: QQ(1, 2)}}, (2, 2), QQ)
    B = SDM({1: {0: QQ(-3, 4)}}, (2, 2), QQ)
    # B row 1 -> 1 + 2 = 3; values are unchanged; shape (4, 2)
    expected = {0: {1: QQ(1, 2)}, 3: {0: QQ(-3, 4)}}
    check(A.vstack(B), expected, (4, 2), QQ)


def test_vstack_order_matters():
    A = make({0: {0: 1}}, (1, 1))
    B = make({0: {0: 2}}, (1, 1))
    # first operand is on top
    check(A.vstack(B), {0: {0: 1}, 1: {0: 2}}, (2, 1))
    check(B.vstack(A), {0: {0: 2}, 1: {0: 1}}, (2, 1))


def test_vstack_same_matrix_repeated():
    A = make({0: {1: 3}}, (2, 2))
    # offsets 0, 2, 4; shape (6, 2)
    check(A.vstack(A, A), {0: {1: 3}, 2: {1: 3}, 4: {1: 3}}, (6, 2))


def test_vstack_does_not_modify_inputs():
    A = make({0: {0: 1}}, (1, 2))
    B = make({0: {1: 2}}, (1, 2))
    A.vstack(B)
    check(A, {0: {0: 1}}, (1, 2))
    check(B, {0: {1: 2}}, (1, 2))


@pytest.mark.parametrize("seed", range(10))
def test_vstack_matches_numpy_dense_stacking(seed):
    rng = np.random.default_rng(seed)
    ncols = int(rng.integers(1, 6))
    dense = []
    matrices = []
    for _ in range(int(rng.integers(2, 5))):
        nrows = int(rng.integers(1, 5))
        block = rng.integers(-2, 3, size=(nrows, ncols))
        dense.append(block)
        rows = [[ZZ(int(v)) for v in row] for row in block]
        matrices.append(SDM.from_list(rows, (nrows, ncols), ZZ))

    result = matrices[0].vstack(*matrices[1:])

    # numpy.vstack is the independent dense reference
    stacked = np.vstack(dense)
    expected = {}
    for i, row in enumerate(stacked):
        nonzero = {j: ZZ(int(v)) for j, v in enumerate(row) if v != 0}
        if nonzero:
            expected[i] = nonzero
    check(result, expected, stacked.shape)


def test_vstack_column_mismatch_raises():
    A = make({0: {0: 1}}, (1, 2))
    B = make({0: {2: 1}}, (1, 3))
    # 2 columns cannot be stacked on 3 columns; the error type is not specified
    with pytest.raises(Exception):
        A.vstack(B)


# NOT SETTLED: vstack of matrices over different domains (e.g. ZZ and QQ): should it raise, or convert them to a common domain?
