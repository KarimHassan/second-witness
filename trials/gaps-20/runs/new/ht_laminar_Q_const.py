import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12, abs=0.0)


def test_returns_real_scalar():
    result = laminar_Q_const()
    assert np.isscalar(result)
    assert np.isrealobj(result)
    assert np.isfinite(result)


def test_repeated_calls_are_identical():
    # A constant: every call must give the same value
    values = np.array([laminar_Q_const() for _ in range(5)])
    # expected: Nu = 4.354 for all five calls
    np.testing.assert_allclose(values, np.full(5, 4.354), rtol=1e-12, atol=0.0)


def test_takes_no_arguments():
    # Signature is laminar_Q_const(), so passing an argument is an error
    with pytest.raises(TypeError):
        laminar_Q_const(1.0)


# LOOKS WRONG: Nu = 4.354 is stated as entirely theoretically derived, but I would expect 48/11 = 4.363636..., the exact result for fully developed laminar flow in a circular pipe with uniform heat flux (about 0.22% higher); these tests confirm only agreement with the docstring, so check 4.354 against the cited VDI Heat Atlas.
# LOOKS WRONG: "Many sources round to 4.36" is stated, but 4.354 rounds to 4.35; 4.36 is the rounding of 48/11 = 4.3636.
