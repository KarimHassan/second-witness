import pytest

from backend.core.disk_space import free_floor

# Ordinary filesystem sizes in bytes.
SIZES = [
    10**9,      # 1 GB  = 1000 * 1000 * 1000
    64 * 2**30, # 64 GiB = 64 * 1073741824 = 68719476736
    10**12,     # 1 TB  = 1000**4
    16 * 2**40, # 16 TiB = 16 * 1099511627776 = 17592186044416
]


@pytest.mark.parametrize("total_bytes", SIZES)
def test_returns_int(total_bytes):
    # The signature states an int result.
    assert isinstance(free_floor(total_bytes), int)


@pytest.mark.parametrize("total_bytes", SIZES)
def test_required_free_space_is_not_negative(total_bytes):
    # An amount of free space cannot be below 0 bytes.
    assert free_floor(total_bytes) >= 0


# NOT SETTLED: how the floor is calculated from total_bytes (a fixed reserve, a fraction of the total, or a combination with limits, and any rounding) is not stated, so no value is tested; what exact rule, constants and units should it follow?
