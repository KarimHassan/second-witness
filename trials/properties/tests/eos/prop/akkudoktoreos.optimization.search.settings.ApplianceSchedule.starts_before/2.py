import numpy as np
import pytest

from akkudoktoreos.optimization.search.settings import ApplianceSchedule


def make_schedule(allowed, min_gap, first_gap=None):
    return ApplianceSchedule(
        allowed_starts=(allowed, allowed),
        min_gap_slots=min_gap,
        first_gap_slots=first_gap,
    )


def test_keeps_only_starts_with_at_least_the_minimum_gap():
    allowed = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    result = make_schedule(allowed, min_gap=3).starts_before(allowed, 8)
    # s + 3 <= 8  ->  s <= 5
    np.testing.assert_array_equal(result, np.array([1, 2, 3, 4, 5]))


def test_start_exactly_the_minimum_gap_before_is_kept():
    allowed = np.array([4, 5, 6])
    result = make_schedule(allowed, min_gap=5).starts_before(allowed, 10)
    # distances: 10-4=6, 10-5=5, 10-6=4; a minimum of 5 keeps 4 and 5
    np.testing.assert_array_equal(result, np.array([4, 5]))


def test_sparse_allowed_starts_are_filtered_in_ascending_order():
    allowed = np.array([2, 7, 11, 19, 23])
    result = make_schedule(allowed, min_gap=4).starts_before(allowed, 20)
    # s <= 20 - 4 = 16  ->  2, 7, 11
    np.testing.assert_array_equal(result, np.array([2, 7, 11]))


def test_starts_at_or_after_the_following_start_are_dropped():
    allowed = np.array([3, 9, 10, 11, 15])
    result = make_schedule(allowed, min_gap=1).starts_before(allowed, 10)
    # s <= 10 - 1 = 9  ->  3, 9
    np.testing.assert_array_equal(result, np.array([3, 9]))


def test_all_starts_kept_when_following_is_late():
    allowed = np.array([1, 4, 8])
    result = make_schedule(allowed, min_gap=2).starts_before(allowed, 50)
    # latest is 8 + 2 = 10 <= 50
    np.testing.assert_array_equal(result, allowed)


def test_no_start_kept_when_following_is_too_early():
    allowed = np.array([5, 6, 7])
    result = make_schedule(allowed, min_gap=4).starts_before(allowed, 8)
    # earliest is 5 + 4 = 9 > 8
    assert len(result) == 0


def test_filters_the_array_passed_in():
    own = np.array([1, 2, 3])
    passed = np.array([4, 6, 8])
    result = make_schedule(own, min_gap=2).starts_before(passed, 8)
    # s <= 8 - 2 = 6  ->  4, 6
    np.testing.assert_array_equal(result, np.array([4, 6]))


def test_slot_zero_uses_first_gap():
    allowed = np.array([0, 1, 2])
    result = make_schedule(allowed, min_gap=4, first_gap=5).starts_before(allowed, 5)
    # slot 0: 0 + 5 = 5 <= 5 kept; slot 1: 1 + 4 = 5 <= 5 kept; slot 2: 6 > 5
    np.testing.assert_array_equal(result, np.array([0, 1]))


def test_slot_zero_dropped_when_first_gap_does_not_fit():
    allowed = np.array([0, 1, 2])
    result = make_schedule(allowed, min_gap=3, first_gap=5).starts_before(allowed, 4)
    # slot 0: 0 + 5 = 5 > 4; slot 1: 1 + 3 = 4 <= 4; slot 2: 5 > 4
    np.testing.assert_array_equal(result, np.array([1]))


def test_slot_zero_uses_min_gap_when_first_gap_is_none():
    allowed = np.array([0, 1, 2])
    result = make_schedule(allowed, min_gap=4, first_gap=None).starts_before(allowed, 4)
    # slot 0: 0 + 4 = 4 <= 4; slot 1: 5 > 4
    np.testing.assert_array_equal(result, np.array([0]))


def test_first_gap_does_not_apply_to_first_array_element_other_than_slot_zero():
    allowed = np.array([2, 3, 4])
    result = make_schedule(allowed, min_gap=3, first_gap=6).starts_before(allowed, 6)
    # none starts in slot 0, so s <= 6 - 3 = 3  ->  2, 3
    np.testing.assert_array_equal(result, np.array([2, 3]))


@pytest.mark.parametrize("following", [3, 4, 5, 9, 14])
def test_result_agrees_with_next_start(following):
    allowed = np.array([0, 1, 2, 5, 8, 12])
    schedule = make_schedule(allowed, min_gap=3, first_gap=4)
    result = schedule.starts_before(allowed, following)
    # documented next_start is the first slot the next cycle may use
    expected = [s for s in allowed.tolist() if schedule.next_start(s) <= following]
    np.testing.assert_array_equal(result, np.array(expected, dtype=int))


def test_input_array_is_not_modified():
    allowed = np.array([1, 3, 5, 7])
    make_schedule(allowed, min_gap=2).starts_before(allowed, 6)
    np.testing.assert_array_equal(allowed, np.array([1, 3, 5, 7]))


# NOT SETTLED: with min_gap_slots=0 (the default), "minimum distance" permits two cycles to start in the same slot, but "after the one at start" may not; may a start equal to `following` be returned?
