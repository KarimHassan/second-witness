import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(min_gap_slots, first_gap_slots=None):
    allowed = np.arange(0, 20)
    return ApplianceSchedule(
        allowed_starts=(allowed, allowed),
        min_gap_slots=min_gap_slots,
        first_gap_slots=first_gap_slots,
    )


def test_keeps_only_starts_at_least_min_gap_before_following():
    schedule = make_schedule(min_gap_slots=3)
    allowed = np.array([1, 2, 5, 6, 7, 8, 9, 10, 12])
    result = schedule.starts_before(allowed, 10)
    # s + 3 <= 10  ->  s <= 7
    np.testing.assert_array_equal(result, np.array([1, 2, 5, 6, 7]))


def test_distance_equal_to_min_gap_is_allowed():
    schedule = make_schedule(min_gap_slots=4)
    result = schedule.starts_before(np.array([5, 6, 7]), 10)
    # distances: 10-5=5, 10-6=4, 10-7=3; minimum is 4
    np.testing.assert_array_equal(result, np.array([5, 6]))


def test_starts_after_following_are_excluded():
    schedule = make_schedule(min_gap_slots=2)
    result = schedule.starts_before(np.array([3, 8, 11, 15]), 9)
    # s <= 9 - 2 = 7
    np.testing.assert_array_equal(result, np.array([3]))


def test_no_start_leaves_the_gap():
    schedule = make_schedule(min_gap_slots=5)
    result = schedule.starts_before(np.array([6, 7, 8]), 10)
    # s <= 10 - 5 = 5, all candidates are later
    assert len(result) == 0


def test_all_starts_leave_the_gap():
    schedule = make_schedule(min_gap_slots=2)
    result = schedule.starts_before(np.array([1, 4, 7]), 15)
    # s <= 15 - 2 = 13
    np.testing.assert_array_equal(result, np.array([1, 4, 7]))


def test_first_gap_applies_to_start_in_slot_zero_and_excludes_it():
    schedule = make_schedule(min_gap_slots=4, first_gap_slots=5)
    result = schedule.starts_before(np.array([0, 1, 2]), 4 + 0)
    # slot 0: 0 + 5 = 5 > 4; slot 1: 1 + 4 = 5 > 4; slot 2: 6 > 4
    assert len(result) == 0


def test_first_gap_does_not_apply_to_later_slots():
    schedule = make_schedule(min_gap_slots=4, first_gap_slots=5)
    result = schedule.starts_before(np.array([0, 1, 2]), 5)
    # slot 0: 0 + 5 = 5 <= 5; slot 1: 1 + 4 = 5 <= 5; slot 2: 2 + 4 = 6 > 5
    np.testing.assert_array_equal(result, np.array([0, 1]))


def test_slot_zero_excluded_while_slot_one_is_kept():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=8)
    result = schedule.starts_before(np.array([0, 1, 2, 3, 4]), 6)
    # slot 0: 0 + 8 = 8 > 6; others: s + 3 <= 6 -> s <= 3
    np.testing.assert_array_equal(result, np.array([1, 2, 3]))


def test_first_gap_none_uses_min_gap_for_slot_zero():
    schedule = make_schedule(min_gap_slots=4, first_gap_slots=None)
    result = schedule.starts_before(np.array([0, 1]), 4)
    # slot 0: 0 + 4 = 4 <= 4; slot 1: 1 + 4 = 5 > 4
    np.testing.assert_array_equal(result, np.array([0]))


def test_filters_the_given_array_not_the_schedules_allowed_starts():
    schedule = make_schedule(min_gap_slots=2)
    result = schedule.starts_before(np.array([3, 9]), 8)
    # s <= 8 - 2 = 6
    np.testing.assert_array_equal(result, np.array([3]))


@pytest.mark.parametrize("following", [5, 9, 14])
def test_result_agrees_with_next_start(following):
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)
    allowed = np.arange(0, 16)
    result = schedule.starts_before(allowed, following)
    # slot 0: 0 + 4 = 4 <= following in every case
    # other s: s + 3 <= following -> s <= following - 3
    expected = np.arange(0, following - 3 + 1)
    np.testing.assert_array_equal(result, expected)
    for start in result:
        assert schedule.next_start(int(start)) <= following
