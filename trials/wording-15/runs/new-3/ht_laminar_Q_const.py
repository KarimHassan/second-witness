import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# These tests check agreement with the documented constant, Nu = 4.354.
# They do not show that 4.354 is physically correct: the analytical solution
# gives 48/11 = 4.363636... (see the note after the last test).


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12, abs=0.0)


def test_returns_real_float_scalar():
    # Signature: -> float; a Nusselt number is a single dimensionless value
    result = laminar_Q_const()
    assert isinstance(result, (float, np.floating))
    assert np.ndim(result) == 0


def test_result_is_finite_and_positive():
    # Nu = 4.354 > 0
    result = laminar_Q_const()
    assert np.isfinite(result)
    assert result > 0.0


def test_repeated_calls_are_identical():
    # No arguments and a constant equation: every call gives the same value
    results = np.array([laminar_Q_const() for _ in range(5)])
    assert np.all(results == results[0])


# LOOKS WRONG: Nu = 4.354, described as theoretically derived and rounding to 4.36, should be Nu = 48/11 = 4.3636 because that is the analytical result for fully developed laminar pipe flow with constant heat flux, while 4.354 is about 0.22% lower and rounds to 4.35 (check the value printed in the cited VDI Heat Atlas against this derivation).

# WORDING: "thermally and hydraulically developed and flows", should be "thermally and hydraulically developed flows".
