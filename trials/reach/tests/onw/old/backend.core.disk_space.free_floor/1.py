import numpy as np
import pytest

from backend.core.disk_space import free_floor

# The documentation gives no formula, fraction or constant for the floor,
# so no exact value is asserted. Only the stated type and meaning are tested.

SIZES = [
    10**9,      # 1 * 1000^3 = 1 GB
    64 * 2**30,  # 64 * 1073741824 = 64 GiB
    10**12,     # 1 * 1000^4 = 1 TB
    16 * 2**40,  # 16 * 1099511627776 = 16 TiB
]


@pytest.mark.parametrize("total_bytes", SIZES)
def test_returns_integer_byte_count(total_bytes):
    result = free_floor(total_bytes)
    # The signature states an int return value.
    assert isinstance(result, (int, np.integer))


@pytest.mark.parametrize("total_bytes", SIZES)
def test_floor_is_not_negative(total_bytes):
    # An amount of free space cannot be below 0 bytes.
    assert free_floor(total_bytes) >= 0


# NOT SETTLED: the documentation gives no rule for the floor (fraction of total_bytes, fixed reserve, minimum or cap), so what number of bytes should be returned for a given filesystem size?
