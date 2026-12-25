import numpy as np
import pytest

from skrf.network import t2z

# The documentation says "Not Implemented Yet" and the return annotation is
# NoReturn, so no call may return a value. There are no numbers to compute.
# NotImplementedError is Python's standard exception for this condition.


@pytest.mark.parametrize(
    "t",
    [
        1.0,  # real number: expected result is no return value, only the exception
        0.5 + 0.5j,  # complex number: same expectation
        np.eye(2, dtype=complex),  # single 2x2 matrix: same expectation
        np.array([[[0.5 + 0.1j, 0.2], [0.1j, 1.5 - 0.2j]]]),  # shape (1, 2, 2): same
        np.tile(np.eye(2, dtype=complex), (3, 1, 1)),  # shape (3, 2, 2): same
    ],
    ids=["real", "complex", "matrix", "one_frequency", "three_frequencies"],
)
def test_t2z_raises_not_implemented(t):
    with pytest.raises(NotImplementedError):
        t2z(t)


def test_t2z_does_not_modify_input():
    t = np.array([[[1 + 1j, 2], [3, 4 - 1j]]])
    original = t.copy()  # a conversion that is not implemented should leave t as given
    with pytest.raises(NotImplementedError):
        t2z(t)
    np.testing.assert_array_equal(t, original)


# LOOKS WRONG: parameter `t` is described as "impedance parameters", expected "scattering transfer parameters", because the summary says the function converts from T to Z.
# LOOKS WRONG: return value `z` is described as "scattering parameters", expected "impedance parameters", because the summary says the output is Z.
# LOOKS WRONG: a "Returns" section promises `z`, expected a statement that the function raises, because it is "Not Implemented Yet" and annotated NoReturn.
# LOOKS WRONG: "See Also" lists `t2z` itself, expected only other functions, because a self-reference gives the reader nothing.
# NOT SETTLED: T to Z conversion depends on a reference impedance, but the signature has no `z0`; what reference impedance (per port and frequency) should the implementation use?
