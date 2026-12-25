import numpy as np
import pytest

from backend.core.disk_space import free_floor

# The documentation gives no formula, fraction or constant for the floor,
# so no test here compares the result with a specific value. The tests check
# only the signature (int in, int out) and that an amount of space is not negative.

SIZES = [
    10**9,       # 1 * 1000^3 bytes
    64 * 2**30,  # 64 * 1073741824 = 68719476736 bytes
    10**12,      # 1 * 1000^4 bytes
    2**50,       # 1024^5 = 1125899906842624 bytes
]


@pytest.mark.parametrize("total_bytes", SIZES)
def test_returns_integer_number_of_bytes(total_bytes):
    result = free_floor(total_bytes)
    assert isinstance(result, (int, np.integer))
    assert not isinstance(result, bool)


@pytest.mark.parametrize("total_bytes", SIZES)
def test_required_free_space_is_not_negative(total_bytes):
    assert free_floor(total_bytes) >= 0  # an amount of free space is at least 0 bytes


@pytest.mark.parametrize("total_bytes", SIZES)
def test_same_filesystem_size_gives_same_floor(total_bytes):
    # the floor is documented as depending on the filesystem's total size
    assert free_floor(total_bytes) == free_floor(total_bytes)


# NOT SETTLED: no formula is given for the floor (fraction of total_bytes, fixed byte count, minimum, maximum or rounding), so what number of bytes should be returned for a given total_bytes?
