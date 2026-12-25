import numpy as np
import pytest

from src.data_gateway.config import number

NAME = "DATA_GATEWAY_TEST_NUMBER_SETTING"


def test_unset_returns_default(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    # variable absent, so the supplied default is the result: 5.0
    assert number(NAME, 5.0, 0.0, 10.0) == 5.0


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("7", 7.0),      # integer text: 7 = 7.0
        ("2.5", 2.5),    # decimal text: 2 + 5/10 = 2.5
        ("1e0", 1.0),    # exponent text: 1 * 10**0 = 1.0
        ("2.5e0", 2.5),  # exponent text: 2.5 * 10**0 = 2.5
    ],
)
def test_valid_value_is_read(monkeypatch, raw, expected):
    monkeypatch.setenv(NAME, raw)
    result = number(NAME, 5.0, 0.0, 10.0)
    assert isinstance(result, float)
    assert np.isclose(result, expected, rtol=0.0, atol=1e-12)


def test_negative_value_within_negative_bounds(monkeypatch):
    monkeypatch.setenv(NAME, "-3.5")
    # -10 < -3.5 < -1, so the result is -3.5
    assert number(NAME, -5.0, -10.0, -1.0) == -3.5


def test_reads_the_named_variable(monkeypatch):
    other = NAME + "_OTHER"
    monkeypatch.setenv(NAME, "3")
    monkeypatch.setenv(other, "8")
    # each name yields its own setting: 3.0 and 8.0
    assert number(NAME, 5.0, 0.0, 10.0) == 3.0
    assert number(other, 5.0, 0.0, 10.0) == 8.0


def test_change_in_environment_is_seen(monkeypatch):
    monkeypatch.setenv(NAME, "3")
    # first read: 3.0
    assert number(NAME, 5.0, 0.0, 10.0) == 3.0
    monkeypatch.setenv(NAME, "4")
    # second read: 4.0
    assert number(NAME, 5.0, 0.0, 10.0) == 4.0


@pytest.mark.parametrize("raw", ["abc", "1.2.3", "12abc", "five"])
def test_non_numeric_value_is_refused(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 100.0)


@pytest.mark.parametrize("raw", ["-0.5", "-100", "10.5", "1000"])
def test_out_of_bounds_value_is_refused(monkeypatch, raw):
    # each value is either below 0 or above 10
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 10.0)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_non_finite_value_is_refused(monkeypatch, raw):
    # none of these lies within the finite interval from 0 to 10
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 10.0)
