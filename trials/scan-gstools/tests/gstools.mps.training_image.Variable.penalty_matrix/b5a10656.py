import numpy as np
import pytest

from gstools.mps.training_image import Variable


def _facies():
    # 6 x 6 grid with the three categories 0, 1, 2: (i + j) mod 3
    return (np.indices((6, 6)).sum(axis=0) % 3).astype(float)


def _matrix():
    # 3 categories -> 3 x 3; symmetric, zero diagonal, largest entry 1
    return np.array(
        [
            [0.0, 0.5, 1.0],
            [0.5, 0.0, 0.25],
            [1.0, 0.25, 0.0],
        ]
    )


def test_penalty_matrix_is_none_by_default_for_categorical():
    var = Variable("facies", _facies())
    # no matrix supplied -> None
    assert var.penalty_matrix is None


def test_penalty_matrix_is_none_for_continuous():
    var = Variable("poro", _facies(), categorical=False)
    # continuous variables cannot carry a matrix -> None
    assert var.penalty_matrix is None


def test_penalty_matrix_returns_supplied_values():
    var = Variable("facies", _facies(), penalty_matrix=_matrix())
    result = var.penalty_matrix
    assert isinstance(result, np.ndarray)
    # 3 categories -> shape (3, 3)
    assert result.shape == (3, 3)
    # the stored matrix is the supplied one, entry for entry
    np.testing.assert_array_equal(result, _matrix())


def test_penalty_matrix_is_not_writeable():
    var = Variable("facies", _facies(), penalty_matrix=_matrix())
    assert var.penalty_matrix.flags.writeable is False


def test_penalty_matrix_rejects_item_assignment():
    var = Variable("facies", _facies(), penalty_matrix=_matrix())
    with pytest.raises(ValueError):
        var.penalty_matrix[0, 1] = 0.75
    # entry [0, 1] keeps its supplied value 0.5
    assert var.penalty_matrix[0, 1] == 0.5


def test_penalty_matrix_is_frozen_against_source_mutation():
    source = _matrix()
    var = Variable("facies", _facies(), penalty_matrix=source)
    source[0, 1] = 0.75
    source[1, 0] = 0.75
    # frozen at construction: still the original values (0.5 at [0, 1])
    np.testing.assert_array_equal(var.penalty_matrix, _matrix())


def test_penalty_matrix_property_cannot_be_reassigned():
    var = Variable("facies", _facies(), penalty_matrix=_matrix())
    with pytest.raises(AttributeError):
        var.penalty_matrix = np.zeros((3, 3))
    np.testing.assert_array_equal(var.penalty_matrix, _matrix())


def test_penalty_matrix_kept_by_replace_of_search_setting():
    var = Variable("facies", _facies(), penalty_matrix=_matrix())
    new = var.replace(n_neighbors=8)
    # only n_neighbors differs (32 -> 8); the matrix is unchanged
    assert new.n_neighbors == 8
    np.testing.assert_array_equal(new.penalty_matrix, _matrix())
    assert new.penalty_matrix.flags.writeable is False


def test_penalty_matrix_on_continuous_variable_raises():
    with pytest.raises(ValueError):
        Variable(
            "poro", _facies(), categorical=False, penalty_matrix=_matrix()
        )


# LOOKS WRONG: `variation_p_norm` is "None unless distance is 'variation'", I would expect it to cover "variation<p>" too, since the constructor accepts that form as a variation distance with an exponent.

# NOT SETTLED: the layout of `penalty_matrix` is undocumented; which category does each row and column correspond to (for example, sorted unique values of the data)?
# NOT SETTLED: the valid matrix entries are undocumented; must it be symmetric, zero on the diagonal and within a set range, and is it stored as given or rescaled?
