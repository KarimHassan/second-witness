import numpy as np
import pytest

from src.data_gateway.config import number

NAME = "PYTEST_NUMBER_SETTING_UNDER_TEST"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("42", 42.0),       # decimal text 42 -> 42.0
        ("2.5", 2.5),       # 2 + 5/10 = 2.5
        ("0.125", 0.125),   # 1/8 = 0.125
        ("1e1", 10.0),      # 1 * 10**1 = 10.0
        ("99.5", 99.5),     # 99 + 1/2 = 99.5, inside (0, 100)
    ],
)
def test_returns_value_from_environment(monkeypatch, raw, expected):
    monkeypatch.setenv(NAME, raw)
    result = number(NAME, 7.0, 0.0, 100.0)
    assert isinstance(result, float)
    assert np.isclose(result, expected, rtol=0.0, atol=1e-12)


def test_returns_negative_value_within_negative_bounds(monkeypatch):
    monkeypatch.setenv(NAME, "-3.5")
    # -10 < -3.5 < -1, so the value is -(3 + 1/2) = -3.5
    assert number(NAME, -5.0, -10.0, -1.0) == -3.5


def test_returns_default_when_setting_is_absent(monkeypatch):
    monkeypatch.delenv(NAME, raising=False)
    # nothing to read, so the default 7.0 applies
    assert number(NAME, 7.0, 0.0, 100.0) == 7.0


def test_reads_the_current_environment_on_each_call(monkeypatch):
    monkeypatch.setenv(NAME, "3")
    assert number(NAME, 7.0, 0.0, 100.0) == 3.0  # "3" -> 3.0
    monkeypatch.setenv(NAME, "4")
    assert number(NAME, 7.0, 0.0, 100.0) == 4.0  # "4" -> 4.0


@pytest.mark.parametrize("raw", ["-0.5", "-1000", "100.5", "1e6"])
def test_refuses_value_outside_bounds(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 7.0, 0.0, 100.0)


@pytest.mark.parametrize("raw", ["abc", "12abc", "1.2.3", "ten"])
def test_refuses_non_numeric_text(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 7.0, 0.0, 100.0)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_refuses_non_finite_value_with_finite_bounds(monkeypatch, raw):
    monkeypatch.setenv(NAME, raw)
    with pytest.raises(Exception):
        number(NAME, 7.0, 0.0, 100.0)
