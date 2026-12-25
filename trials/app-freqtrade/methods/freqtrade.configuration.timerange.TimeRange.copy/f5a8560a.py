import pytest

from freqtrade.configuration.timerange import TimeRange


CASES = [
    ("date", "date", 1_600_000_000, 1_700_000_000),
    ("date", None, 1_600_000_000, 0),
    (None, "date", 0, 1_700_000_000),
    ("index", "line", 10, 20),
    (None, None, 0, 0),
]


def state(timerange):
    return (timerange.starttype, timerange.stoptype, timerange.startts, timerange.stopts)


@pytest.mark.parametrize("args", CASES)
def test_copy_has_same_values(args):
    original = TimeRange(*args)
    duplicate = original.copy()
    assert state(duplicate) == args  # a copy holds the four constructor values unchanged


@pytest.mark.parametrize("args", CASES)
def test_copy_is_new_timerange_object(args):
    original = TimeRange(*args)
    duplicate = original.copy()
    assert isinstance(duplicate, TimeRange)
    assert duplicate is not original


@pytest.mark.parametrize("args", CASES)
def test_copy_leaves_original_unchanged(args):
    original = TimeRange(*args)
    original.copy()
    assert state(original) == args  # copying does not change the source values


def test_changing_copy_does_not_change_original():
    original = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    duplicate = original.copy()
    duplicate.starttype = None
    duplicate.stoptype = None
    duplicate.startts = 1
    duplicate.stopts = 2
    assert state(original) == ("date", "date", 1_600_000_000, 1_700_000_000)


def test_changing_original_does_not_change_copy():
    original = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    duplicate = original.copy()
    original.starttype = None
    original.stoptype = None
    original.startts = 1
    original.stopts = 2
    assert state(duplicate) == ("date", "date", 1_600_000_000, 1_700_000_000)


def test_subtract_start_on_copy_is_independent():
    original = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    duplicate = original.copy()
    duplicate.subtract_start(3600)
    assert duplicate.startts == 1_599_996_400  # 1_600_000_000 - 3600
    assert original.startts == 1_600_000_000  # original is not shifted


def test_subtract_start_on_original_is_independent():
    original = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    duplicate = original.copy()
    original.subtract_start(3600)
    assert original.startts == 1_599_996_400  # 1_600_000_000 - 3600
    assert duplicate.startts == 1_600_000_000  # copy is not shifted


def test_copy_of_parsed_timerange():
    original = TimeRange.parse_timerange("20200101-20200201")
    duplicate = original.copy()
    assert duplicate is not original
    assert state(duplicate) == state(original)  # same values as the source


def test_copy_of_copy_is_independent():
    original = TimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    first = original.copy()
    second = first.copy()
    second.startts = 5
    assert first.startts == 1_600_000_000  # unaffected by the second copy
    assert original.startts == 1_600_000_000  # unaffected by the second copy


def test_copy_preserves_subclass():
    class CustomTimeRange(TimeRange):
        pass

    original = CustomTimeRange("date", "date", 1_600_000_000, 1_700_000_000)
    duplicate = original.copy()
    assert type(duplicate) is CustomTimeRange  # the return annotation is Self
    assert state(duplicate) == ("date", "date", 1_600_000_000, 1_700_000_000)
