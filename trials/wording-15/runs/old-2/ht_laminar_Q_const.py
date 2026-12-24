import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# These tests check agreement with the documented equation, Nu = 4.354.
# They do not independently validate that constant: the classical analytical
# solution for fully developed laminar pipe flow with uniform heat flux gives
# Nu = 48/11 = 4.363636... (see LOOKS WRONG below).


def test_returns_documented_nusselt_number():
    # Documented equation: Nu = 4.354 (dimensionless, no arithmetic required)
    expected = 4.354
    assert laminar_Q_const() == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_return_type_is_float():
    # Signature: laminar_Q_const() -> float
    assert isinstance(laminar_Q_const(), float)


def test_result_is_repeatable():
    # A constant must be identical on every call: 4.354 each time
    values = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(values, np.full(5, 4.354), rtol=1e-12, atol=0.0)


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I would expect 48/11 = 4.363636..., because solving the fully developed energy equation with a parabolic velocity profile and uniform wall heat flux gives that value (about 0.22% higher).
# LOOKS WRONG: "Many sources round to 4.36" is stated about 4.354, but 4.354 rounds to 4.35; 4.36 is the rounding of 48/11 = 4.3636.
# LOOKS WRONG: Bergman et al. [2] is cited for Nu = 4.354, but I would expect that text to give Nu = 48/11, printed as 4.36, so it would not support the stated constant; VDI [3] may be the only source of 4.354 and should be checked.
