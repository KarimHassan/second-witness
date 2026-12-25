import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh

# Coverage is very limited: the documentation does not define the array layouts or `scale`.
# These tests check only the case with no inverters. They do NOT verify the idle rules,
# the energy calculation, or the effect of `left_out` on an existing inverter.


@pytest.mark.parametrize("slot_h", [0.25, 1.0])
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_no_inverters_have_no_standby_demand(slot_h, scale):
    # Assumes one row per inverter. The column count is arbitrary, as there are no rows.
    i_fields = np.zeros((0, 64), dtype=np.int64)
    grid_factor = np.zeros(0, dtype=np.float64)
    discharged_raw = np.zeros(0, dtype=np.float64)

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, slot_h, scale, -1)

    # sum over zero inverters = 0 Wh, for any slot length or scale
    assert result == 0.0


# NOT SETTLED: the layout of i_fields, grid_factor and discharged_raw (axes, columns, indexing, where standby power and battery are stored) is not given; which entries describe each inverter and its battery?
# NOT SETTLED: the meaning and unit of scale, and of grid_factor and discharged_raw, are not given; how does each enter the standby energy and the test for "discharged" or "charged from the grid"?
