import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh

# LIMITED COVERAGE: passing these tests is NOT evidence that the idle-standby rule is correct.
# The documentation does not give the layout of i_fields, the indexing of grid_factor and
# discharged_raw, or the meaning of scale. No populated inverter can be built without
# guessing them, so the following are untested: inverters without a battery, discharging
# batteries, grid charging, full batteries, left_out, and the Wh arithmetic.
# Only the case with no inverters follows from the documentation alone.


@pytest.mark.parametrize(
    "slot_h, scale",
    [
        (0.25, 1.0),
        (1.0, 1.0),
        (1.0, 0.5),
    ],
)
def test_no_inverters_have_no_standby_demand(slot_h, scale):
    i_fields = np.empty((0, 0), dtype=np.int64)
    grid_factor = np.empty(0, dtype=np.float64)
    discharged_raw = np.empty(0, dtype=np.float64)

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, slot_h, scale, -1)

    # Sum of standby energy over zero idle inverters = 0 Wh, for any slot length or scale.
    assert result == pytest.approx(0.0)


# NOT SETTLED: the layout of i_fields (orientation, field positions, standby power unit, battery reference) and the indexing of grid_factor and discharged_raw are not given; which entries describe each inverter and its battery?
# NOT SETTLED: the meaning of scale is not given; what quantity does it multiply or convert, and does it apply to the returned Wh?
