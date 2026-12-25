# These tests cover only the case with no inverters. They are NOT evidence that the
# standby calculation is correct: the documentation does not say how inverters,
# batteries or standby power are laid out in the input arrays, so no populated
# input can be built without guessing.
# Assumed here: i_fields is a 2-D integer array with one row per inverter, and
# the other two arrays are 1-D float arrays.

import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh


@pytest.mark.parametrize("slot_h", [0.25, 1.0])
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_no_inverters_have_no_standby_demand(slot_h, scale):
    i_fields = np.zeros((0, 16), dtype=np.int64)
    grid_factor = np.zeros(0, dtype=np.float64)
    discharged_raw = np.zeros(0, dtype=np.float64)

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, slot_h, scale, -1)

    # sum over zero idle inverters = 0 Wh, whatever the slot length or scale
    assert result == pytest.approx(0.0)


# NOT SETTLED: the layout of i_fields, grid_factor and discharged_raw is undocumented; which fields hold the battery link and standby power, and are the two float arrays indexed by inverter or by battery?
# NOT SETTLED: the meaning of scale and the formula for the result are undocumented; is it the sum over idle inverters of standby power [W] * slot_h * scale, or is scale applied differently?
