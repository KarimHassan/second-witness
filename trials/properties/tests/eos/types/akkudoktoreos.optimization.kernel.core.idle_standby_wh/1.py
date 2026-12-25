import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh

# Scope: the documentation does not give the layout of i_fields or the meaning of scale.
# These tests therefore cover only results that depend on neither. They do NOT verify
# the standby amount, the idle conditions, or that left_out removes exactly one inverter.

N = 32  # square table, so there are N inverters whichever axis indexes them


@pytest.mark.parametrize("slot_h", [0.25, 1.0])
def test_no_inverters_have_no_standby_demand(slot_h):
    result = idle_standby_wh(
        np.zeros((0, 0), dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        slot_h,
        1.0,
        -1,
    )
    # sum over no inverters = 0 Wh
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("left_out", [-1, 0, N - 1])
@pytest.mark.parametrize("slot_h", [0.25, 1.0])
def test_inverters_with_all_zero_fields_have_no_standby_demand(slot_h, left_out):
    result = idle_standby_wh(
        np.zeros((N, N), dtype=np.float64),
        np.zeros(N, dtype=np.float64),
        np.zeros(N, dtype=np.float64),
        slot_h,
        1.0,
        left_out,
    )
    # every standby rating is 0 W, so 0 W * slot_h = 0 Wh
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("grid_factor, discharged", [(0.0, 0.0), (1.0, 0.0), (0.0, 500.0)])
def test_zero_standby_stays_zero_for_any_battery_activity(grid_factor, discharged):
    result = idle_standby_wh(
        np.zeros((N, N), dtype=np.float64),
        np.full(N, grid_factor, dtype=np.float64),
        np.full(N, discharged, dtype=np.float64),
        1.0,
        1.0,
        -1,
    )
    # idle or not, each inverter contributes 0 W * 1 h = 0 Wh
    assert result == pytest.approx(0.0)


# NOT SETTLED: the layout of i_fields (axis order, columns for standby power and battery, "no battery" marker) is not given, so the standby sum and idle rules are untested; what is it?
# NOT SETTLED: scale has no stated unit or role (and grid_factor and discharged_raw no stated indexing); what does it multiply, and are those arrays indexed by battery or by inverter?
