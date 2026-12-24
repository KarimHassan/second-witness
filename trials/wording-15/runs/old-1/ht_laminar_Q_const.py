import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# These tests check agreement with the documented equation, Nu = 4.354.
# Passing them does not show that 4.354 is the correct theoretical value
# (see the note after the last test).


def test_returns_documented_nusselt_number():
    # Documented equation: Nu = 4.354
    expected = 4.354
    assert laminar_Q_const() == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_returns_float():
    # Signature: laminar_Q_const() -> float
    assert isinstance(laminar_Q_const(), float)


def test_returns_finite_positive_scalar():
    # Nu = 4.354 is a single finite number greater than 0
    result = laminar_Q_const()
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result > 0.0


def test_repeated_calls_return_same_value():
    # A constant: every call must give 4.354
    results = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(results, np.full(5, 4.354), rtol=1e-12, atol=0.0)


# LOOKS WRONG: Nu = 4.354 is stated as entirely theoretically derived, but I would expect 48/11 = 4.363636..., because that is the analytical solution for fully developed laminar pipe flow with constant heat flux (4.354 may come from the VDI developing-flow correlation).
# LOOKS WRONG: "Many sources round to 4.36" is stated alongside 4.354, but I would expect a value that rounds to 4.36 such as 48/11, because 4.354 rounds to 4.35.
