import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_laminar_Q_const_matches_documented_value():
    # Documented equation: Nu = 4.354, a constant with no inputs
    expected = 4.354
    assert laminar_Q_const() == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_laminar_Q_const_returns_real_scalar():
    result = laminar_Q_const()
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_laminar_Q_const_is_repeatable():
    # Two calls must both give the documented 4.354
    results = np.array([laminar_Q_const(), laminar_Q_const()])
    np.testing.assert_allclose(results, np.array([4.354, 4.354]), rtol=1e-12, atol=0.0)


# LOOKS WRONG: Nu = 4.354 is called theoretically derived, but I would expect 48/11 = 4.363636..., the analytical result for fully developed laminar pipe flow with uniform heat flux (about 0.22% higher); passing tests only show agreement with the docstring, so check the value against [3].
# LOOKS WRONG: "Many sources round to 4.36" implies 4.36 is a rounding of 4.354, but 4.354 rounds to 4.35, whereas 48/11 rounds to 4.36.
