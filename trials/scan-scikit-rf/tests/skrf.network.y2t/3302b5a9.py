import numpy as np
import pytest

from skrf.network import y2t

# The documentation says "Not Implemented Yet" and the return type is NoReturn,
# so every call must raise instead of returning a value. There are therefore no
# numerical expected values to compute. The exception type is not documented.


@pytest.mark.parametrize(
    "y",
    [
        # scalar real admittance: no return value, so the call raises
        0.02,
        # scalar complex admittance: no return value, so the call raises
        0.02 + 0.01j,
        # nested list (array-like), one 2x2 matrix: the call raises
        [[0.02 + 0j, -0.01 + 0j], [-0.01 + 0j, 0.02 + 0j]],
        # one 2-port matrix as an ndarray: the call raises
        np.array([[0.02, -0.01], [-0.01, 0.02]], dtype=complex),
        # stack of 3 frequencies, shape (3, 2, 2): the call raises
        np.tile(np.array([[0.02, -0.01], [-0.01, 0.02]], dtype=complex), (3, 1, 1)),
    ],
    ids=["real_scalar", "complex_scalar", "nested_list", "matrix", "frequency_stack"],
)
def test_y2t_never_returns(y):
    with pytest.raises(Exception):
        y2t(y)


# LOOKS WRONG: the summary and Returns section describe a Y-to-T conversion, I would expect no promised result, because it also says "Not Implemented Yet" and is typed NoReturn.
# LOOKS WRONG: the signature takes only y, I would expect a reference impedance z0 as well, because scattering-transfer parameters are defined relative to it.
# LOOKS WRONG: y is described as "impedance parameters", I would expect "admittance parameters", because the summary and the function name say Y.
# LOOKS WRONG: t is described as "scattering parameters", I would expect "scattering-transfer parameters", because T and S parameters are different quantities.
# LOOKS WRONG: y is annotated as np.ndarray, I would expect an array-like or number type, because the Parameters section allows both.
