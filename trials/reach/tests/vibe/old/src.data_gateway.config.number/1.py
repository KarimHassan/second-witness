import numpy as np
import pytest

from src.data_gateway.config import number

NAME = "PYTEST_BOUNDED_NUMBER_SETTING"


def test_unset_returns_default(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    # variable absent, so the default 5.0 applies
    assert number(NAME, 5.0, 0.0, 10.0) == 5.0


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("7", 7.0),  # decimal integer 7 -> 7.0
        ("2.5", 2.5),  # 2 + 5/10 = 2.5
        ("1e0", 1.0),  # 1 * 10**0 = 1.0
    ],
)
def test_set_value_inside_bounds_is_returned(monkeypatch, raw, expected):
    monkeypatch.setenv(NAME, raw)
    result = number(NAME, 5.0, 0.0, 10.0)
    assert isinstance(result, float)
    assert np.isclose(result, expected, rtol=0.0, atol=1e-12)


def test_negative_value_inside_negative_bounds(monkeypatch):
    monkeypatch.setenv(NAME, "-3.5")
    # -10 < -3.5 < -1, so the value is returned unchanged
    assert number(NAME, -5.0, -10.0, -1.0) == -3.5


def test_reads_the_named_variable(monkeypatch):
    other = NAME + "_OTHER"
    monkeypatch.setenv(NAME, "3")
    monkeypatch.setenv(other, "8")
    # each name maps to its own value: 3 -> 3.0 and 8 -> 8.0
    assert number(NAME, 5.0, 0.0, 10.0) == 3.0
    assert number(other, 5.0, 0.0, 10.0) == 8.0


@pytest.mark.parametrize("raw", ["abc", "1.2.3", "12abc"])
def test_non_numeric_value_is_refused(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 100.0)


@pytest.mark.parametrize("raw", ["-0.5", "10.5", "-1000", "1000"])
def test_out_of_bounds_value_is_refused(monkeypatch, raw):
    # each value is either below the minimum 0 or above the maximum 10
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 10.0)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_non_finite_value_is_refused(monkeypatch, raw):
    # none of these is a number lying within [0, 10]
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 5.0, 0.0, 10.0)
