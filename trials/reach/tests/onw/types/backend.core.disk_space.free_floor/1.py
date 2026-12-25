import pytest

from backend.core.disk_space import free_floor

# The documentation gives no formula, so no particular value is asserted.
# Only the integer return type and the fact that an amount of free space
# cannot be negative are checked.
SIZES = [
    10**9,      # 1 GB = 1 000 000 000 bytes
    64 * 2**30,  # 64 GiB = 64 * 1 073 741 824 = 68 719 476 736 bytes
    10**12,     # 1 TB = 1 000 000 000 000 bytes
    2**50,      # 1 PiB = 1 125 899 906 842 624 bytes
]


@pytest.mark.parametrize("total_bytes", SIZES)
def test_free_floor_returns_int(total_bytes):
    assert isinstance(free_floor(total_bytes), int)


@pytest.mark.parametrize("total_bytes", SIZES)
def test_free_floor_is_not_negative(total_bytes):
    assert free_floor(total_bytes) >= 0


# NOT SETTLED: how the floor is calculated from total_bytes is not stated (fixed amount, fraction, minimum or maximum, and rounding); what exact formula and constants should it follow?
