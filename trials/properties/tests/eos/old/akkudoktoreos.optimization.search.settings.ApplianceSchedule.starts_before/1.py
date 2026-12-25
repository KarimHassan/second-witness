import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(min_gap_slots=0, first_gap_slots=None, allowed_starts=None):
    if allowed_starts is None:
        allowed_starts = (np.arange(0, 24), np.arange(0, 24))
    return ApplianceSchedule(
        allowed_starts=allowed_starts,
        min_gap_slots=min_gap_slots,
        first_gap_slots=first_gap_slots,
    )


def test_keeps_starts_that_leave_at_least_the_minimum_gap():
    schedule = make_schedule(min_gap_slots=3)
    allowed = np.array([1, 2, 5, 6, 7, 8, 9, 12])

    result = schedule.starts_before(allowed, 10)

    # start + 3 <= 10  ->  start <= 10 - 3 = 7
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.array([1, 2, 5, 6, 7]))


@pytest.mark.parametrize(
    "following, expected",
    [
        (8, [2, 4]),  # start <= 8 - 4 = 4
        (9, [2, 4, 5]),  # start <= 9 - 4 = 5
        (10, [2, 4, 5, 6]),  # start <= 10 - 4 = 6
    ],
)
def test_gap_exactly_equal_to_minimum_is_sufficient(following, expected):
    schedule = make_schedule(min_gap_slots=4)
    allowed = np.array([2, 4, 5, 6, 7])

    result = schedule.starts_before(allowed, following)

    np.testing.assert_array_equal(result, np.array(expected))


def test_default_gap_of_zero_excludes_only_later_starts():
    schedule = make_schedule()
    allowed = np.array([1, 3, 5, 7])

    result = schedule.starts_before(allowed, 5)

    # start + 0 <= 5  ->  start <= 5
    np.testing.assert_array_equal(result, np.array([1, 3, 5]))


def test_first_gap_applies_to_start_in_slot_zero():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)
    allowed = np.array([0, 1, 2])

    result = schedule.starts_before(allowed, 3)

    # slot 0: 0 + 4 = 4 > 3, excluded
    # slot 1: 1 + 3 = 4 > 3, excluded
    # slot 2: 2 + 3 = 5 > 3, excluded
    assert result.size == 0


def test_slot_zero_is_kept_when_first_gap_is_met_exactly():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)
    allowed = np.array([0, 1, 2])

    result = schedule.starts_before(allowed, 4)

    # slot 0: 0 + 4 = 4 <= 4, kept
    # slot 1: 1 + 3 = 4 <= 4, kept
    # slot 2: 2 + 3 = 5 > 4, excluded
    np.testing.assert_array_equal(result, np.array([0, 1]))


def test_first_gap_does_not_apply_to_later_slots():
    schedule = make_schedule(min_gap_slots=2, first_gap_slots=6)
    allowed = np.array([0, 1, 2, 3, 4])

    result = schedule.starts_before(allowed, 5)

    # slot 0: 0 + 6 = 6 > 5, excluded
    # slots 1..3: 1 + 2 = 3, 2 + 2 = 4, 3 + 2 = 5, all <= 5, kept
    # slot 4: 4 + 2 = 6 > 5, excluded
    np.testing.assert_array_equal(result, np.array([1, 2, 3]))


def test_first_gap_none_uses_minimum_gap_for_slot_zero():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=None)
    allowed = np.array([0, 1])

    result = schedule.starts_before(allowed, 3)

    # slot 0: 0 + 3 = 3 <= 3, kept
    # slot 1: 1 + 3 = 4 > 3, excluded
    np.testing.assert_array_equal(result, np.array([0]))


def test_filters_the_given_array_rather_than_the_stored_starts():
    schedule = make_schedule(
        min_gap_slots=2,
        allowed_starts=(np.array([0, 1, 2]), np.array([10, 11])),
    )
    allowed = np.array([4, 6, 9])

    result = schedule.starts_before(allowed, 8)

    # start <= 8 - 2 = 6
    np.testing.assert_array_equal(result, np.array([4, 6]))


def test_returns_nothing_when_no_start_leaves_the_gap():
    schedule = make_schedule(min_gap_slots=5)
    allowed = np.array([6, 7, 8])

    result = schedule.starts_before(allowed, 10)

    # start <= 10 - 5 = 5, and every allowed start is at least 6
    assert result.size == 0


def test_returns_all_starts_when_next_cycle_is_far_away():
    schedule = make_schedule(min_gap_slots=2, first_gap_slots=3)
    allowed = np.array([0, 4, 8])

    result = schedule.starts_before(allowed, 20)

    # 0 + 3 = 3, 4 + 2 = 6, 8 + 2 = 10, all <= 20
    np.testing.assert_array_equal(result, np.array([0, 4, 8]))
