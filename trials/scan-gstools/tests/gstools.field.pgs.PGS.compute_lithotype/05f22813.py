import numpy as np
import pytest

from gstools.field.pgs import PGS

# The tree dictionary layout (a "root" node, "decision" nodes with
# func/args/yes_branch/no_branch, "leaf" nodes with action) and the data keys
# "Z1", "Z2", ... are not part of the method's documentation. They are taken
# from the DecisionTree schema used by GSTools.


def above(data, key, threshold):
    return data[key] > threshold


def decision(key, threshold, yes, no):
    return {
        "type": "decision",
        "func": above,
        "args": {"key": key, "threshold": threshold},
        "yes_branch": yes,
        "no_branch": no,
    }


def leaf(phase):
    return {"type": "leaf", "action": phase}


def one_split(key="Z1", threshold=0.0):
    return {
        "root": decision(key, threshold, "high", "low"),
        "high": leaf(5),
        "low": leaf(2),
    }


def two_splits():
    # Z1 > 0 gives phase 1; otherwise Z2 > 0.5 gives phase 2, else phase 3
    return {
        "root": decision("Z1", 0.0, "a", "node"),
        "node": decision("Z2", 0.5, "b", "c"),
        "a": leaf(1),
        "b": leaf(2),
        "c": leaf(3),
    }


def test_one_dimensional_field_given_directly():
    field = np.array([-2.0, -0.1, 0.1, 3.0])
    result = PGS(1, field).compute_lithotype(tree=one_split())
    # values > 0 are phase 5, others phase 2: [-2, -0.1, 0.1, 3] -> [2, 2, 5, 5]
    expected = np.array([2, 2, 5, 5])
    assert result.shape == (4,)
    np.testing.assert_array_equal(result, expected)


def test_two_dimensional_structured_labels():
    z1 = np.array([[1.0, -1.0, -1.0], [-2.0, 2.0, -3.0]])
    z2 = np.array([[0.0, 1.0, 0.0], [2.0, -2.0, 0.2]])
    result = PGS(2, [z1, z2]).compute_lithotype(tree=two_splits())
    # row 0: z1=1>0 -> 1; z1<0, z2=1>0.5 -> 2; z1<0, z2=0<0.5 -> 3
    # row 1: z1<0, z2=2>0.5 -> 2; z1=2>0 -> 1; z1<0, z2=0.2<0.5 -> 3
    expected = np.array([[1, 2, 3], [2, 1, 3]])
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result, expected)


def test_second_field_is_addressed_separately_from_first():
    z1 = np.array([[1.0, 1.0], [-1.0, -1.0]])
    z2 = np.array([[1.0, -1.0], [1.0, -1.0]])
    result = PGS(2, [z1, z2]).compute_lithotype(tree=one_split("Z2"))
    # only z2 > 0 matters: columns give phase 5 then phase 2
    expected = np.array([[5, 2], [5, 2]])
    np.testing.assert_array_equal(result, expected)


def test_unstructured_points():
    z1 = np.array([0.4, -0.4, -0.4, 0.9, -0.9])
    z2 = np.array([0.0, 0.9, 0.1, 0.9, 0.6])
    result = PGS(2, [z1, z2]).compute_lithotype(tree=two_splits())
    # z1>0 -> 1; z2=0.9>0.5 -> 2; z2=0.1<0.5 -> 3; z1>0 -> 1; z2=0.6>0.5 -> 2
    expected = np.array([1, 2, 3, 1, 2])
    assert result.shape == (5,)
    np.testing.assert_array_equal(result, expected)


def test_three_dimensional_domain():
    z1 = np.arange(24, dtype=float).reshape(2, 3, 4) - 11.5
    z2 = np.ones((2, 3, 4))
    z3 = np.zeros((2, 3, 4))
    result = PGS(3, [z1, z2, z3]).compute_lithotype(tree=one_split())
    # z1 runs from -11.5 to 11.5: flat indices 0..11 are negative (phase 2),
    # indices 12..23 are positive (phase 5)
    expected = np.array([2] * 12 + [5] * 12).reshape(2, 3, 4)
    assert result.shape == (2, 3, 4)
    np.testing.assert_array_equal(result, expected)


def test_stored_tree_is_reused():
    field = np.array([-1.0, 1.0, -1.0])
    pgs = PGS(1, field)
    first = np.array(pgs.compute_lithotype(tree=one_split()), copy=True)
    second = pgs.compute_lithotype()
    # [-1, 1, -1] against threshold 0 -> [2, 5, 2] on both calls
    expected = np.array([2, 5, 2])
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)


def test_input_fields_are_not_modified():
    z1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
    z2 = np.array([[0.0, 1.0], [0.0, 1.0]])
    z1_before, z2_before = z1.copy(), z2.copy()
    PGS(2, [z1, z2]).compute_lithotype(tree=two_splits())
    np.testing.assert_array_equal(z1, z1_before)
    np.testing.assert_array_equal(z2, z2_before)


def test_no_tree_available_raises():
    pgs = PGS(1, np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        pgs.compute_lithotype()


def test_fewer_fields_than_dimensions_raises():
    field = np.ones((3, 3))
    with pytest.raises(ValueError):
        PGS(2, [field]).compute_lithotype(tree=one_split())


def test_more_fields_than_dimensions_raises():
    field = np.ones((3, 3))
    with pytest.raises(ValueError):
        PGS(2, [field, field, field]).compute_lithotype(tree=one_split())


# LOOKS WRONG: the tree is said to be applied "to the coordinates of the plurigaussian fields", I would expect it to be applied to the field values at each point, because lithotype phases in plurigaussian simulation are determined by the Gaussian values, not by spatial position.

# NOT SETTLED: the tree dictionary layout and the names under which field values reach the decision functions are not documented; what schema and keys should callers use?
# NOT SETTLED: "builds or reuses" does not say what happens when a new `tree` is passed while one is already stored; should the new one replace it?
