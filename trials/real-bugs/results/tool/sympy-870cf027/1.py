import numpy as np
import pytest

from sympy import QQ, ZZ
from sympy.polys.matrices.sdm import SDM


def make(rows, shape, domain=ZZ):
    """Build an SDM from {row: {col: int}} holding only nonzero entries."""
    elems = {i: {j: domain(v) for j, v in row.items()} for i, row in rows.items()}
    return SDM(elems, shape, domain)


def as_dict(M):
    return {i: dict(row) for i, row in M.items()}


def from_array(a):
    """Build a ZZ SDM from a 2-D numpy integer array."""
    rows = {}
    for i in range(a.shape[0]):
        row = {j: int(a[i, j]) for j in range(a.shape[1]) if a[i, j] != 0}
        if row:
            rows[i] = row
    return make(rows, a.shape)


def dense(M):
    """Expand an SDM into a numpy object array, independently of SDM methods."""
    out = np.zeros(M.shape, dtype=object)
    for i, row in M.items():
        for j, v in row.items():
            out[i, j] = int(v)
    return out


def test_two_matrices_documented_example():
    A = make({0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}}, (2, 2))
    B = make({0: {0: 5, 1: 6}, 1: {0: 7, 1: 8}}, (2, 2))
    C = A.vstack(B)
    # A keeps rows 0, 1; B rows 0, 1 move to 0+2=2, 1+2=3
    expected = {0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}, 2: {0: 5, 1: 6}, 3: {0: 7, 1: 8}}
    assert isinstance(C, SDM)
    assert as_dict(C) == expected
    assert C.shape == (4, 2)  # (2+2, 2)
    assert C.domain == ZZ


def test_three_matrices_documented_example():
    A = make({0: {0: 1, 1: 2}, 1: {0: 3, 1: 4}}, (2, 2))
    B = make({0: {0: 5, 1: 6}, 1: {0: 7, 1: 8}}, (2, 2))
    C = make({0: {0: 9, 1: 10}, 1: {0: 11, 1: 12}}, (2, 2))
    R = A.vstack(B, C)
    # offsets: A at 0, B at 2, C at 2+2=4
    expected = {
        0: {0: 1, 1: 2}, 1: {0: 3, 1: 4},
        2: {0: 5, 1: 6}, 3: {0: 7, 1: 8},
        4: {0: 9, 1: 10}, 5: {0: 11, 1: 12},
    }
    assert as_dict(R) == expected
    assert R.shape == (6, 2)  # (2+2+2, 2)


def test_different_row_counts():
    A = make({0: {2: 1}}, (1, 3))
    B = make({0: {0: 2}, 2: {1: 3}}, (3, 3))
    C = make({1: {2: 4}}, (2, 3))
    R = A.vstack(B, C)
    # offsets: A 0, B 1, C 1+3=4; rows: 0, 1+0=1, 1+2=3, 4+1=5
    assert as_dict(R) == {0: {2: 1}, 1: {0: 2}, 3: {1: 3}, 5: {2: 4}}
    assert R.shape == (6, 3)  # (1+3+2, 3)


def test_trailing_zero_rows_still_offset_next_block():
    A = make({0: {0: 1}}, (3, 2))
    B = make({0: {1: 2}}, (1, 2))
    R = A.vstack(B)
    # B's row goes to 0+3=3, using A's shape, not A's number of stored rows
    assert as_dict(R) == {0: {0: 1}, 3: {1: 2}}
    assert R.shape == (4, 2)  # (3+1, 2)


def test_zero_matrix_in_middle():
    A = make({0: {0: 1}}, (1, 2))
    Z = make({}, (2, 2))
    B = make({0: {1: 5}}, (1, 2))
    R = A.vstack(Z, B)
    # B's row goes to 1+2=3
    assert as_dict(R) == {0: {0: 1}, 3: {1: 5}}
    assert R.shape == (4, 2)  # (1+2+1, 2)


def test_all_zero_matrices():
    R = make({}, (2, 3)).vstack(make({}, (4, 3)))
    assert as_dict(R) == {}
    assert R.shape == (6, 3)  # (2+4, 3)


def test_no_other_matrices():
    A = make({1: {0: 7}}, (2, 2))
    R = A.vstack()
    # stacking A alone gives A
    assert as_dict(R) == {1: {0: 7}}
    assert R.shape == (2, 2)
    assert R.domain == ZZ


def test_rational_domain():
    A = make({}, (1, 2), QQ)
    A = SDM({0: {0: QQ(1, 2)}}, (1, 2), QQ)
    B = SDM({0: {1: QQ(-3, 4)}}, (1, 2), QQ)
    R = A.vstack(B)
    # B's row goes to 0+1=1; values unchanged
    assert as_dict(R) == {0: {0: QQ(1, 2)}, 1: {1: QQ(-3, 4)}}
    assert R.shape == (2, 2)  # (1+1, 2)
    assert R.domain == QQ


def test_order_of_arguments_matters():
    A = make({0: {0: 1}}, (1, 1))
    B = make({0: {0: 2}}, (1, 1))
    assert as_dict(A.vstack(B)) == {0: {0: 1}, 1: {0: 2}}  # A on top
    assert as_dict(B.vstack(A)) == {0: {0: 2}, 1: {0: 1}}  # B on top


def test_inputs_not_modified():
    A = make({0: {0: 1}}, (2, 2))
    B = make({1: {1: 2}}, (2, 2))
    A.vstack(B)
    assert as_dict(A) == {0: {0: 1}}
    assert as_dict(B) == {1: {1: 2}}
    assert A.shape == (2, 2)
    assert B.shape == (2, 2)


def test_same_matrix_repeated():
    A = make({0: {1: 3}}, (2, 2))
    R = A.vstack(A, A)
    # offsets 0, 2, 4
    assert as_dict(R) == {0: {1: 3}, 2: {1: 3}, 4: {1: 3}}
    assert R.shape == (6, 2)  # (2*3, 2)


@pytest.mark.parametrize("seed", range(10))
def test_matches_numpy_vstack(seed):
    rng = np.random.default_rng(seed)
    ncols = int(rng.integers(1, 6))
    arrays = [
        rng.integers(-2, 3, size=(int(rng.integers(1, 5)), ncols))
        for _ in range(int(rng.integers(2, 5)))
    ]
    mats = [from_array(a) for a in arrays]
    R = mats[0].vstack(*mats[1:])
    expected = np.vstack(arrays)  # reference dense stacking
    assert R.shape == expected.shape
    assert np.array_equal(dense(R), expected)
    # SDM stores only nonzero elements
    assert all(row and all(v != 0 for v in row.values()) for row in R.values())


def test_column_mismatch_is_rejected():
    A = make({0: {0: 1}}, (1, 2))
    B = make({0: {2: 1}}, (1, 3))
    # 2 columns and 3 columns cannot form one matrix by vertical stacking
    with pytest.raises(Exception):
        A.vstack(B)


# NOT SETTLED: mixed domains (e.g. a ZZ matrix stacked on a QQ matrix) are not covered, so should vstack reject them or convert to a common domain?
