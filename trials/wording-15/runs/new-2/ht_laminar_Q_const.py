import inspect

import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const

# Documented equation: Nu = 4.354 [-]
# These tests check agreement with the documented constant. They do not show
# that 4.354 is the exact theoretical value (see the note at the end).
DOCUMENTED_NU = 4.354


def test_returns_documented_nusselt_number():
    # Nu = 4.354, taken directly from the documented equation
    assert laminar_Q_const() == pytest.approx(DOCUMENTED_NU, rel=1e-12, abs=0.0)


def test_returns_float():
    # The signature states -> float
    assert isinstance(laminar_Q_const(), float)


def test_result_is_finite_scalar():
    # A Nusselt number for this case is one finite number: 4.354
    result = laminar_Q_const()
    assert np.ndim(result) == 0
    assert np.isfinite(result)


def test_takes_no_parameters():
    # Fully developed laminar Nu is independent of Re and Pr, so there are 0 inputs
    assert len(inspect.signature(laminar_Q_const).parameters) == 0


def test_repeated_calls_give_same_value():
    # Constant function: each of the 5 calls must give 4.354
    results = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(results, np.full(5, DOCUMENTED_NU), rtol=1e-12, atol=0.0)


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I expect 48/11 = 4.363636 for fully developed laminar pipe flow at constant heat flux (about 0.22% higher; it rounds to 4.36, whereas 4.354 rounds to 4.35), so the constant should be checked against the derivation and the cited VDI text even though the tests above assert the documented 4.354.

# WORDING: "thermally and hydraulically developed and flows" has a stray "and"; it should read "thermally and hydraulically developed flows".
