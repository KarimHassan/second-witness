import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(min_gap_slots, first_gap_slots=None, allowed=None):
    if allowed is None:
        allowed = np.arange(20)
    return ApplianceSchedule(
        allowed_starts=(allowed, allowed),
        min_gap_slots=min_gap_slots,
        first_gap_slots=first_gap_slots,
    )


def test_keeps_only_starts_at_least_min_gap_before_following():
    schedule = make_schedule(min_gap_slots=4)
    allowed = np.array([1, 3, 5, 6, 7, 9, 12])

    result = schedule.starts_before(allowed, 10)

    # s + 4 <= 10 means s <= 6: 1, 3, 5, 6
    np.testing.assert_array_equal(result, np.array([1, 3, 5, 6]))


def test_start_exactly_min_gap_before_following_is_kept():
    schedule = make_schedule(min_gap_slots=3)

    result = schedule.starts_before(np.array([4, 5, 6]), 8)

    # 4 + 3 = 7 <= 8, 5 + 3 = 8 <= 8, 6 + 3 = 9 > 8
    np.testing.assert_array_equal(result, np.array([4, 5]))


def test_all_starts_kept_when_following_is_late_enough():
    schedule = make_schedule(min_gap_slots=2)

    result = schedule.starts_before(np.array([1, 4, 8]), 15)

    # latest: 8 + 2 = 10 <= 15
    np.testing.assert_array_equal(result, np.array([1, 4, 8]))


def test_no_start_kept_when_following_is_too_early():
    schedule = make_schedule(min_gap_slots=5)

    result = schedule.starts_before(np.array([3, 4, 6]), 7)

    # earliest: 3 + 5 = 8 > 7
    assert len(result) == 0


def test_slot_zero_uses_first_gap():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)

    result = schedule.starts_before(np.array([0, 1, 2]), 3)

    # slot 0: 0 + 4 = 4 > 3, dropped; slot 1: 1 + 3 = 4 > 3; slot 2: 2 + 3 = 5 > 3
    assert len(result) == 0


def test_slot_zero_dropped_while_later_slot_is_kept():
    schedule = make_schedule(min_gap_slots=2, first_gap_slots=6)

    result = schedule.starts_before(np.array([0, 1, 2, 3, 4]), 5)

    # slot 0: 0 + 6 = 6 > 5, dropped
    # others: s + 2 <= 5 means s <= 3: 1, 2, 3
    np.testing.assert_array_equal(result, np.array([1, 2, 3]))


def test_slot_zero_kept_when_first_gap_is_met_exactly():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)

    result = schedule.starts_before(np.array([0, 1, 2]), 4)

    # 0 + 4 = 4 <= 4, 1 + 3 = 4 <= 4, 2 + 3 = 5 > 4
    np.testing.assert_array_equal(result, np.array([0, 1]))


def test_first_gap_none_falls_back_to_min_gap():
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=None)

    result = schedule.starts_before(np.array([0, 1, 2]), 3)

    # 0 + 3 = 3 <= 3, 1 + 3 = 4 > 3, 2 + 3 = 5 > 3
    np.testing.assert_array_equal(result, np.array([0]))


def test_first_gap_does_not_apply_to_first_element_other_than_slot_zero():
    schedule = make_schedule(min_gap_slots=2, first_gap_slots=10)

    result = schedule.starts_before(np.array([1, 2, 5]), 6)

    # no start is slot 0: 1 + 2 = 3, 2 + 2 = 4, both <= 6; 5 + 2 = 7 > 6
    np.testing.assert_array_equal(result, np.array([1, 2]))


def test_filters_the_given_array_not_the_stored_allowed_starts():
    schedule = make_schedule(min_gap_slots=2, allowed=np.arange(20))

    result = schedule.starts_before(np.array([3, 7, 11]), 10)

    # 3 + 2 = 5 and 7 + 2 = 9 are <= 10; 11 + 2 = 13 > 10
    np.testing.assert_array_equal(result, np.array([3, 7]))


@pytest.mark.parametrize("following", [3, 4, 5, 9, 14])
def test_agrees_with_next_start(following):
    schedule = make_schedule(min_gap_slots=3, first_gap_slots=4)
    allowed = np.array([0, 1, 2, 5, 6, 11])

    result = schedule.starts_before(allowed, following)

    # keep s when the first slot for the next cycle is no later than following
    expected = [s for s in allowed.tolist() if schedule.next_start(s) <= following]
    np.testing.assert_array_equal(result, np.array(expected, dtype=int))
