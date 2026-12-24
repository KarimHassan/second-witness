import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_documented_nusselt_number():
    # Documented equation: Nu = 4.354 (a constant, no arithmetic needed)
    expected = 4.354
    assert laminar_Q_const() == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_return_type_is_float():
    # Signature: laminar_Q_const() -> float
    assert isinstance(laminar_Q_const(), float)


def test_return_value_is_finite_positive_scalar():
    result = laminar_Q_const()
    # Nu = 4.354 is a single finite number greater than zero
    assert np.ndim(result) == 0
    assert np.isfinite(result)
    assert result > 0.0


def test_repeated_calls_give_same_value():
    # A constant: every call must give Nu = 4.354
    results = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(results, np.full(5, 4.354), rtol=1e-12, atol=0.0)


# LOOKS WRONG: Nu = 4.354 is stated as theoretically derived, but I would expect 48/11 = 4.363636..., because that is the analytical result for fully developed laminar pipe flow with constant heat flux (about 0.22% higher); the tests above only confirm agreement with the documented 4.354.
# LOOKS WRONG: "Many sources round to 4.36, but [3] does not" presents 4.354 as the unrounded form of 4.36, but 4.354 rounds to 4.35; 4.36 is the rounding of 48/11, so the VDI figure should be checked as a possible misprint or different value.
# LOOKS WRONG: [1], [2] and [3] are all cited for Nu = 4.354, but I would expect Bergman et al. [2] to give 48/11, about 4.36, so that citation does not support the returned digits.
