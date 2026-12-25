import numpy as np
import pytest

from skrf.network import z2t


# The documentation says "Not Implemented yet" and annotates the return as
# NoReturn: a call must raise instead of returning a value. No exception type
# is stated, so only Exception is required. No converted values are tested.

@pytest.mark.parametrize(
    "z",
    [
        # one frequency, 2-port; expected: no return value, raises
        np.array([[[75 + 0j, 25 + 0j], [25 + 0j, 75 + 0j]]]),
        # three frequencies, 2-port; expected: no return value, raises
        np.array([[[60 + 5j, 20 - 2j], [20 - 2j, 80 + 1j]]] * 3),
        # a number, which the documentation lists as input; expected: raises
        50 + 0j,
    ],
    ids=["single_frequency", "multi_frequency", "scalar"],
)
def test_z2t_does_not_return(z):
    with pytest.raises(Exception):
        z2t(z)


# LOOKS WRONG: "Returns s: scattering parameters", I would expect "t: scattering transfer parameters", because the name z2t and the summary describe a conversion to T.
# LOOKS WRONG: a return value is documented, but the text says "Not Implemented yet" and the annotation is NoReturn; I would expect the Returns section to be removed or the conversion to be implemented.
# LOOKS WRONG: "See Also" under z2t lists z2t itself, I would expect only other functions, because a self-reference gives the reader nothing.
# NOT SETTLED: the signature has no reference impedance, although converting Z to scattering quantities depends on one; should a future implementation accept z0, and with what default?
# NOT SETTLED: no T-parameter port ordering or wave convention is given; which definition of the T matrix should a future implementation return?
