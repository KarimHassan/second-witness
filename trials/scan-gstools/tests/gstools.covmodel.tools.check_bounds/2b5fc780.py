import pytest

from gstools.covmodel.tools import check_bounds

INTERVAL_TYPES = ["oo", "oc", "co", "cc"]


@pytest.mark.parametrize(
    "bounds",
    [
        [0.0, 1.0],  # 0 < 1, type defaults to "cc"
        [-5.0, -2.0],  # -5 < -2
        [-1.5, 2.5],  # -1.5 < 2.5
        [1e-10, 1e10],  # 1e-10 < 1e10
    ],
)
def test_ordered_two_value_bounds_are_valid(bounds):
    assert bool(check_bounds(bounds)) is True  # lower < upper


@pytest.mark.parametrize("interval", INTERVAL_TYPES)
def test_each_documented_interval_type_is_valid(interval):
    # 0 < 1 and the type is one of the four documented ones
    assert bool(check_bounds([0.0, 1.0, interval])) is True


@pytest.mark.parametrize(
    "bounds",
    [
        [1.0, 0.0],  # lower 1 > upper 0
        [-2.0, -5.0],  # lower -2 > upper -5
        [2.5, -1.5],  # lower 2.5 > upper -1.5
    ],
)
def test_reversed_two_value_bounds_are_invalid(bounds):
    assert bool(check_bounds(bounds)) is False  # no interval has lower > upper


@pytest.mark.parametrize("interval", INTERVAL_TYPES)
def test_reversed_bounds_are_invalid_for_each_interval_type(interval):
    # lower 3 > upper 1, so invalid whatever the type
    assert bool(check_bounds([3.0, 1.0, interval])) is False


@pytest.mark.parametrize("interval", ["xx", "open", "co_", "c"])
def test_undocumented_interval_type_is_invalid(interval):
    # not among "oo", "oc", "co", "cc"
    assert bool(check_bounds([0.0, 1.0, interval])) is False


def test_single_value_is_invalid():
    # 1 value < minimum of 2
    assert bool(check_bounds([1.0])) is False


def test_four_values_are_invalid():
    # 4 values > maximum of 3
    assert bool(check_bounds([0.0, 1.0, "cc", 2.0])) is False


# NOT SETTLED: the return value is not documented (these tests assume True/False), so should invalid bounds return False or raise an error?
# NOT SETTLED: equal bounds such as [1.0, 1.0] give a single point under "cc", so should they count as valid?
