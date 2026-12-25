# SCOPE: these tests cover only the case with no inverters. A pass is NOT evidence that the
# standby demand is calculated correctly. The documentation does not give the layout of
# i_fields or the formula for the demand, so the idle, discharging, grid-charging, full-battery
# and left_out rules are untested.
# The only layout assumption is that i_fields is a two-dimensional integer array.

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh


@pytest.mark.parametrize("slot_h", [0.25, 1.0])
@pytest.mark.parametrize("left_out", [-1])
def test_no_inverters_have_no_standby_demand(slot_h, left_out):
    i_fields = np.zeros((0, 0), dtype=np.int64)
    grid_factor = np.zeros(0, dtype=np.float64)
    discharged_raw = np.zeros(0, dtype=np.float64)

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, slot_h, 1.0, left_out)

    # no inverters, so the sum over idle inverters is empty: 0 Wh
    assert result == pytest.approx(0.0)


# NOT SETTLED: the layout of i_fields and the indexing of grid_factor and discharged_raw are not given; which entries hold each inverter's standby power and battery, and are the two arrays indexed by inverter or battery?
# NOT SETTLED: the demand has no formula and scale is undefined; is it standby power [W] * slot_h * scale summed over idle inverters, and what does scale represent?
