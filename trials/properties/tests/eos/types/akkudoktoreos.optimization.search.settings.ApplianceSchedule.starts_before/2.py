import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(min_gap_slots, first_gap_slots=None):
    slots = np.arange(0, 21)
    return ApplianceSchedule(
        allowed_starts=(slots, slots),
        min_gap_slots=min_gap_slots,
        first_gap_slots=first_gap_slots,
    )


def test_starts_leaving_at_least_the_gap_are_kept():
    schedule = make_schedule(min_gap_slots=4)
    allowed = np.array([1, 3, 5, 6, 7, 9, 12])
    result = schedule.starts_before(allowed, 10)
    # s + 4 <= 10  ->  s <= 10 - 4 = 6
    np.testing.assert_array_equal(result, np.array([1, 3, 5, 6]))


def test_distance_equal_to_gap_is_allowed_and_one_less_is_not():
    schedule = make_schedule(min_gap_slots=3)
    result = schedule.starts_before(np.array([7, 8]), 10)
    # 10 - 7 = 3 >= 3 (kept); 10 - 8 = 2 < 3 (dropped)
    np.testing.assert_array_equal(result, np.array([7]))


def test_starts_at_or_after_following_are_dropped():
    schedule = make_schedule(min_gap_slots=2)
    result = schedule.starts_before(np.array([2, 8, 10, 11, 15]), 10)
    # s <= 10 - 2 = 8
    np.testing.assert_array_equal(result, np.array([2, 8]))


def test_slot_zero_uses_min_gap_when_first_gap_is_none():
    schedule = make_schedule(min_gap_slots=4, first_gap_slots=None)
    result = schedule.starts_before(np.array([0, 1, 2]), 4)
    # slot 0: 0 + 4 = 4 <= 4 (kept); slot 1: 1 + 4 = 5 > 4; slot 2: 2 + 4 = 6 > 4
    np.testing.assert_array_equal(result, np.array([0]))


def test_longer_first_gap_drops_slot_zero_only():
    schedule = make_schedule(min_gap_slots=4, first_gap_slots=5)
    result = schedule.starts_before(np.array([0, 1, 2]), 5)
    # slot 0: 0 + 5 = 5 <= 5 (kept at following=5)
    # slot 1: 1 + 4 = 5 <= 5 (kept); slot 2: 2 + 4 = 6 > 5
    np.testing.assert_array_equal(result, np.array([0, 1]))

    result = schedule.starts_before(np.array([0, 1, 2]), 4)
    # slot 0: 0 + 5 = 5 > 4; slot 1: 1 + 4 = 5 > 4; slot 2: 2 + 4 = 6 > 4
    np.testing.assert_array_equal(result, np.array([], dtype=int))


def test_first_gap_applies_only_to_a_start_in_slot_zero():
    schedule = make_schedule(min_gap_slots=2, first_gap_slots=6)
    result = schedule.starts_before(np.array([0, 1, 2, 3, 4]), 5)
    # slot 0: 0 + 6 = 6 > 5 (dropped)
    # others: s <= 5 - 2 = 3
    np.testing.assert_array_equal(result, np.array([1, 2, 3]))


@pytest.mark.parametrize(
    "following, expected",
    [
        (6, [2]),  # s <= 6 - 4 = 2
        (9, [2, 5]),  # s <= 9 - 4 = 5
        (12, [2, 5, 8]),  # s <= 12 - 4 = 8
    ],
)
def test_result_follows_the_position_of_the_next_cycle(following, expected):
    schedule = make_schedule(min_gap_slots=4)
    result = schedule.starts_before(np.array([2, 5, 8]), following)
    np.testing.assert_array_equal(result, np.array(expected))


def test_all_starts_kept_when_following_is_late_enough():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)
    result = schedule.starts_before(np.array([0, 4, 9]), 20)
    # slot 0: 0 + 4 = 4 <= 20; 4 + 3 = 7 <= 20; 9 + 3 = 12 <= 20
    np.testing.assert_array_equal(result, np.array([0, 4, 9]))


def test_no_start_leaves_the_gap():
    schedule = make_schedule(min_gap_slots=8)
    result = schedule.starts_before(np.array([3, 4, 5]), 10)
    # s <= 10 - 8 = 2, and every start is at least 3
    np.testing.assert_array_equal(result, np.array([], dtype=int))


def test_input_array_is_not_modified():
    schedule = make_schedule(min_gap_slots=4)
    allowed = np.array([1, 5, 9])
    schedule.starts_before(allowed, 9)
    np.testing.assert_array_equal(allowed, np.array([1, 5, 9]))
