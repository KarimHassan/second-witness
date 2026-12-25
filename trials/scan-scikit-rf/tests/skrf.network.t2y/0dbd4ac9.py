import numpy as np
import pytest

from skrf.network import t2y

# The documentation says "Not Implemented Yet" and the signature returns NoReturn,
# so the expected behaviour for any input is that no value is returned: the call
# raises. No exception type is documented, so only Exception is required.


def test_t2y_raises_for_frequency_stack_of_two_port_matrices():
    # shape (nfreq=1, 2, 2); expected: no y returned, an exception is raised
    t = np.array([[[1 + 0j, 0j], [0j, 1 + 0j]]])
    with pytest.raises(Exception):
        t2y(t)


def test_t2y_raises_for_multiple_frequencies():
    # 3 frequencies x (2 x 2) identity matrices; expected: exception
    t = np.tile(np.eye(2, dtype=complex), (3, 1, 1))
    with pytest.raises(Exception):
        t2y(t)


def test_t2y_raises_for_general_complex_values():
    # arbitrary non-trivial complex t-parameters; expected: exception
    t = np.array([[[1.5 + 0.2j, 0.3 - 0.1j], [0.2 + 0.4j, 0.9 - 0.3j]]])
    with pytest.raises(Exception):
        t2y(t)


def test_t2y_raises_for_nested_list():
    # "array-like" input; expected: exception
    t = [[[1 + 0j, 0.1j], [0.1j, 1 + 0j]]]
    with pytest.raises(Exception):
        t2y(t)


def test_t2y_raises_for_number():
    # "number" input; expected: exception
    with pytest.raises(Exception):
        t2y(1 + 1j)


# LOOKS WRONG: the summary says "Not Implemented Yet" with return type NoReturn, but the text also promises a conversion returning y; I would expect either a working conversion or no documented return value, since both cannot hold.
# LOOKS WRONG: the signature takes only t, but I would expect a reference impedance z0 as well, because admittance in siemens cannot be determined from transfer parameters without it.
# LOOKS WRONG: t is described as "array-like or number", but I would expect a square matrix (or stack of them) with an even port count, because a single number does not define transfer parameters between input and output ports.
# LOOKS WRONG: "See Also" lists t2y itself, where I would expect only other functions, such as y2t's counterparts, because a self-reference gives the reader nothing.
