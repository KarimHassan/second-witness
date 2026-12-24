import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


# These tests check agreement with the documented equation, Nu = 4.354.
# Passing them does not show that 4.354 is physically correct (see the note below).


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=0, abs=1e-12)


def test_returns_finite_real_float():
    # The signature promises a float; Nu = 4.354 is finite and positive.
    result = laminar_Q_const()
    assert isinstance(result, float)
    assert np.isfinite(result)
    assert result > 0


def test_repeated_calls_return_same_value():
    # A constant: every call must give Nu = 4.354.
    results = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(results, np.full(5, 4.354), rtol=0, atol=1e-12)


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I would expect 48/11 = 4.363636..., the analytical result for fully developed laminar pipe flow with uniform heat flux (4.354 is about 0.22% lower).
# LOOKS WRONG: the Notes say many sources round to 4.36 while [3] does not, but 4.354 rounds to 4.35, so 4.36 is a rounding of 48/11 and not of the stated value; check the figure in [3] for a typo or a different basis.
