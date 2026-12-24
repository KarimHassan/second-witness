import numpy as np
import pytest

from ht.conv_internal import laminar_Q_const


def test_returns_documented_value():
    # Documented equation: Nu = 4.354
    # This checks agreement with the docstring, not with the analytical value 48/11.
    assert laminar_Q_const() == pytest.approx(4.354, rel=1e-12, abs=0)


def test_returns_float():
    # Signature: laminar_Q_const() -> float
    assert isinstance(laminar_Q_const(), float)


def test_repeated_calls_give_same_value():
    # A constant: every call should give Nu = 4.354
    values = np.array([laminar_Q_const() for _ in range(5)])
    np.testing.assert_allclose(values, np.full(5, 4.354), rtol=1e-12, atol=0)


# LOOKS WRONG: Nu = 4.354 is stated as entirely theoretically derived, but I expect 48/11 = 4.363636..., because that is the analytical result for developed laminar pipe flow with constant heat flux (the tests above only confirm the documented 4.354, which is about 0.22% lower).
# LOOKS WRONG: "Many sources round to 4.36, but [3] does not" presents 4.354 as the unrounded form of 4.36, but 4.354 rounds to 4.35, whereas 48/11 rounds to 4.36.

# WORDING: "developed and flows" should be "developed flows".
# WORDING: "Perry`s" uses a backtick and should be "Perry's".
