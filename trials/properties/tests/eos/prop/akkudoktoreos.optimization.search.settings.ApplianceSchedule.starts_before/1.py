import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(allowed, min_gap, first_gap=None):
    return ApplianceSchedule(
        allowed_starts=(allowed, allowed),
        min_gap_slots=min_gap,
        first_gap_slots=first_gap,
    )


def check(result, expected):
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.array(expected, dtype=int))


def test_keeps_only_starts_at_least_min_gap_before_following():
    allowed = np.arange(1, 11)
    schedule = make_schedule(allowed, min_gap=3)
    # s + 3 <= 8  ->  s <= 8 - 3 = 5
    check(schedule.starts_before(allowed, 8), [1, 2, 3, 4, 5])


def test_distance_equal_to_min_gap_is_enough():
    allowed = np.array([4, 5, 6])
    schedule = make_schedule(allowed, min_gap=4)
    # 9 - 4 = 5 >= 4 ok; 9 - 5 = 4 >= 4 ok; 9 - 6 = 3 < 4 not ok
    check(schedule.starts_before(allowed, 9), [4, 5])


def test_sparse_allowed_starts_are_filtered_in_order():
    allowed = np.array([2, 7, 11, 19, 30])
    schedule = make_schedule(allowed, min_gap=5)
    # limit 20 - 5 = 15  ->  2, 7, 11
    check(schedule.starts_before(allowed, 20), [2, 7, 11])


def test_all_starts_kept_when_following_is_late():
    allowed = np.array([1, 3, 5])
    schedule = make_schedule(allowed, min_gap=2)
    # limit 40 - 2 = 38  ->  all
    check(schedule.starts_before(allowed, 40), [1, 3, 5])


def test_no_start_kept_when_following_is_too_early():
    allowed = np.array([6, 7, 8])
    schedule = make_schedule(allowed, min_gap=4)
    # limit 9 - 4 = 5 < 6  ->  none
    assert schedule.starts_before(allowed, 9).size == 0


def test_uses_the_given_array_not_the_stored_allowed_starts():
    stored = np.array([1, 2, 3])
    given = np.array([4, 6, 8])
    schedule = make_schedule(stored, min_gap=2)
    # limit 8 - 2 = 6  ->  4, 6 from the given array
    check(schedule.starts_before(given, 8), [4, 6])


def test_slot_zero_uses_longer_first_gap():
    allowed = np.array([0, 1, 2])
    schedule = make_schedule(allowed, min_gap=4, first_gap=5)
    # slot 0: 0 + 5 = 5 > 4 not ok
    # slot 1: 1 + 4 = 5 > 4 not ok
    # slot 2: 2 + 4 = 6 > 4 not ok
    assert schedule.starts_before(allowed, 4).size == 0


def test_first_gap_applies_only_to_slot_zero():
    allowed = np.array([0, 1, 2])
    schedule = make_schedule(allowed, min_gap=4, first_gap=7)
    # slot 0: 0 + 7 = 7 > 6 not ok
    # slot 1: 1 + 4 = 5 <= 6 ok
    # slot 2: 2 + 4 = 6 <= 6 ok
    check(schedule.starts_before(allowed, 6), [1, 2])


def test_slot_zero_kept_when_first_gap_is_met():
    allowed = np.array([0, 1, 2, 3])
    schedule = make_schedule(allowed, min_gap=4, first_gap=5)
    # slot 0: 0 + 5 = 5 <= 5 ok
    # slot 1: 1 + 4 = 5 <= 5 ok
    # slot 2: 2 + 4 = 6 > 5 not ok
    check(schedule.starts_before(allowed, 5), [0, 1])


def test_slot_zero_uses_min_gap_when_first_gap_is_none():
    allowed = np.array([0, 1, 2])
    schedule = make_schedule(allowed, min_gap=4, first_gap=None)
    # slot 0: 0 + 4 = 4 <= 4 ok; slot 1: 1 + 4 = 5 > 4 not ok
    check(schedule.starts_before(allowed, 4), [0])


@pytest.mark.parametrize("following", [3, 6, 9, 14])
def test_result_agrees_with_next_start(following):
    allowed = np.arange(0, 12)
    schedule = make_schedule(allowed, min_gap=3, first_gap=4)
    # next_start(0) = 4; next_start(s) = s + 3 for s > 0
    expected = [s for s in range(12) if (4 if s == 0 else s + 3) <= following]
    check(schedule.starts_before(allowed, following), expected)


def test_input_array_is_not_modified():
    allowed = np.array([0, 2, 4, 6])
    original = allowed.copy()
    schedule = make_schedule(allowed, min_gap=2, first_gap=3)
    schedule.starts_before(allowed, 5)
    np.testing.assert_array_equal(allowed, original)
