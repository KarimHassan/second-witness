import numpy as np
import pytest

from src.data_gateway.config import number

NAME = "PYTEST_NUMBER_SETTING_UNDER_TEST"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("7", 7.0),        # decimal integer 7 -> 7.0
        ("2.5", 2.5),      # 2 + 5/10 = 2.5
        ("1e1", 10.0),     # 1 * 10**1 = 10
        ("99.75", 99.75),  # 99 + 3/4 = 99.75
    ],
)
def test_valid_setting_is_returned_as_number(monkeypatch, raw, expected):
    monkeypatch.setenv(NAME, raw)
    result = number(NAME, 50.0, 1.0, 100.0)
    assert isinstance(result, float)
    assert np.isclose(result, expected, rtol=0.0, atol=1e-12)


def test_negative_setting_within_negative_bounds(monkeypatch):
    monkeypatch.setenv(NAME, "-3.5")
    # -10 < -3.5 < -1, so the value is -(3 + 1/2) = -3.5
    assert number(NAME, -5.0, -10.0, -1.0) == -3.5


def test_unset_setting_gives_default(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    # nothing to read, so the supplied default 42.5 is the value
    assert number(NAME, 42.5, 1.0, 100.0) == 42.5


def test_setting_is_read_under_the_given_name(monkeypatch):
    other = NAME + "_OTHER"
    monkeypatch.setenv(NAME, "3")
    monkeypatch.setenv(other, "8")
    assert number(NAME, 5.0, 0.0, 10.0) == 3.0  # NAME holds 3
    assert number(other, 5.0, 0.0, 10.0) == 8.0  # other holds 8


def test_change_in_environment_is_seen_on_next_read(monkeypatch):
    monkeypatch.setenv(NAME, "3")
    assert number(NAME, 5.0, 0.0, 10.0) == 3.0  # first value is 3
    monkeypatch.setenv(NAME, "4")
    assert number(NAME, 5.0, 0.0, 10.0) == 4.0  # second value is 4


@pytest.mark.parametrize("raw", ["abc", "12abc", "1.2.3", "ten"])
def test_non_numeric_setting_is_refused(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 50.0, 1.0, 100.0)


@pytest.mark.parametrize("raw", ["0.5", "-20", "100.5", "1000"])
def test_out_of_bounds_setting_is_refused(monkeypatch, raw):
    # each value is either below the minimum 1 or above the maximum 100
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 50.0, 1.0, 100.0)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_non_finite_setting_is_refused(monkeypatch, raw):
    # none of these lies within the finite interval from 1 to 100
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 50.0, 1.0, 100.0)
