import numpy as np
import pytest

from gstools.tools.geometric import set_anis


@pytest.mark.parametrize(
    "dim, anis",
    [
        (2, [0.5]),  # 2 - 1 = 1 transversal direction
        (3, [0.5, 0.25]),  # 3 - 1 = 2 transversal directions
        (4, [0.5, 0.25, 2.0]),  # 4 - 1 = 3 transversal directions
    ],
)
def test_exact_number_of_ratios_is_unchanged(dim, anis):
    result = set_anis(dim, list(anis))
    # already dim - 1 ratios, so expected == input
    np.testing.assert_allclose(result, anis)
    assert len(result) == len(anis)


@pytest.mark.parametrize("dim", [2, 3, 4, 7])
def test_no_ratios_given_fills_all_with_one(dim):
    result = set_anis(dim, [])
    # dim - 1 missing ratios, each filled with 1
    expected = np.ones(dim - 1)
    assert len(result) == dim - 1
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "dim, anis, expected_sorted",
    [
        (3, [0.5], [0.5, 1.0]),  # 2 needed - 1 given = one 1
        (4, [0.5], [0.5, 1.0, 1.0]),  # 3 needed - 1 given = two 1s
        (4, [2.0, 3.0], [1.0, 2.0, 3.0]),  # 3 needed - 2 given = one 1
        (5, [0.25, 0.5], [0.25, 0.5, 1.0, 1.0]),  # 4 - 2 = two 1s
    ],
)
def test_too_few_ratios_are_filled_with_one(dim, anis, expected_sorted):
    result = set_anis(dim, list(anis))
    assert len(result) == dim - 1
    # position of the filled 1s is not specified, so compare contents only
    np.testing.assert_allclose(np.sort(result), expected_sorted)


def test_filling_keeps_the_order_of_given_ratios():
    result = set_anis(5, [3.0, 2.0])
    # 4 needed - 2 given = two 1s; dropping them leaves [3, 2] in order
    given = [value for value in result if not np.isclose(value, 1.0)]
    assert len(result) == 4
    np.testing.assert_allclose(given, [3.0, 2.0])


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_too_many_ratios_are_fitted_to_dimension(dim):
    anis = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = set_anis(dim, list(anis))
    # fitting the dimension means dim - 1 ratios
    assert len(result) == dim - 1
    # which ratios are kept is not specified; each must be one of those given
    for value in result:
        assert np.any(np.isclose(value, anis))


def test_one_dimension_has_no_transversal_ratios():
    result = set_anis(1, [0.5])
    # 1 - 1 = 0 transversal directions
    assert len(result) == 0


@pytest.mark.parametrize("anis", [[0.5], [0.5, 0.25], [0.5, 0.25, 2.0]])
def test_return_type_is_list(anis):
    result = set_anis(3, anis)
    # documented return type is list
    assert isinstance(result, list)


def test_returned_ratios_are_floats():
    result = set_anis(4, [2])
    # documented element type is float, including the filled values
    for value in result:
        assert isinstance(value, (float, np.floating))


# NOT SETTLED: placement of the filled 1s, should they go after the given ratios (first transversal directions keep them) or before them?
# NOT SETTLED: excess ratios, when more than dim - 1 are given, should the first ones, the last ones, or neither (an error) be used?
