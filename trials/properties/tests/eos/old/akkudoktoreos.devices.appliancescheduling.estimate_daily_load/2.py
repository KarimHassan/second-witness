# INCOMPLETE COVERAGE: passing these tests is NOT evidence that the function is correct.
# The documentation and signature given do not define AppliancePlanInput (its fields,
# constructor, or how energy, duration, windows, gap, deadline and recurrence are expressed).
# Only the no-appliance cases are tested, because anything else would rest on guessed fields.
# Placement, time windows, cycle gaps, deadlines, "once" appliances and skip_planned_days
# filtering are all UNTESTED.

import numpy as np
import pendulum
import pytest

from akkudoktoreos.devices.appliancescheduling import estimate_daily_load


def _slot0():
    return pendulum.datetime(2025, 1, 15, 0, 0, tz="Europe/Berlin")


@pytest.mark.parametrize(
    "start_slot, end_slot, expected_length",
    [
        (0, 24, 24),  # 24 - 0 = 24
        (24, 48, 24),  # 48 - 24 = 24
        (5, 12, 7),  # 12 - 5 = 7
        (30, 31, 1),  # 31 - 30 = 1
        (10, 100, 90),  # 100 - 10 = 90
    ],
)
def test_no_appliances_gives_zero_load_over_requested_range(start_slot, end_slot, expected_length):
    result = estimate_daily_load([], _slot0(), start_slot, end_slot)

    assert isinstance(result, np.ndarray)
    assert result.shape == (expected_length,)
    # no appliances: sum of no loads = 0 Wh in every slot
    np.testing.assert_array_equal(result, np.zeros(expected_length))


def test_no_appliances_with_skip_planned_days_gives_zero_load():
    result = estimate_daily_load([], _slot0(), 24, 72, skip_planned_days=True)

    # 72 - 24 = 48 slots, each 0 Wh because there is nothing to schedule or skip
    assert result.shape == (48,)
    np.testing.assert_array_equal(result, np.zeros(48))


# NOT SETTLED: AppliancePlanInput is not defined in what was provided; what are its fields, types and units, so that runs with real appliances can be tested?
# NOT SETTLED: the signature has no slot duration; how long is a slot, or which input defines it?
