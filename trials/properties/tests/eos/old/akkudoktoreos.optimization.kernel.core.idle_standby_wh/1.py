# WARNING: these tests do NOT show that idle_standby_wh is correct.
# The documentation does not give the layout of i_fields or the meaning of grid_factor,
# discharged_raw and scale. So the idle rules (no battery, discharging, grid charging,
# left_out) and any non-zero energy value are UNTESTED. Only zero-demand cases are checked.
import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.core import idle_standby_wh

# A square all-zero table, so every entry is zero whichever axis holds the inverters.
N = 64


def _zero_inputs():
    return np.zeros((N, N)), np.zeros(N), np.zeros(N)


@pytest.mark.parametrize("left_out", [-1, 0])
@pytest.mark.parametrize("slot_h", [0.25, 1.0])
def test_zero_inverter_data_gives_zero_demand(left_out, slot_h):
    i_fields, grid_factor, discharged_raw = _zero_inputs()

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, slot_h, 1.0, left_out)

    # every standby rating is 0 W: 0 W * slot_h = 0 Wh
    assert result == pytest.approx(0.0)


def test_zero_length_slot_gives_zero_energy():
    i_fields, grid_factor, discharged_raw = _zero_inputs()

    result = idle_standby_wh(i_fields, grid_factor, discharged_raw, 0.0, 1.0, -1)

    # energy = power * duration = power * 0 h = 0 Wh
    assert result == pytest.approx(0.0)


def test_inputs_are_not_modified():
    i_fields, grid_factor, discharged_raw = _zero_inputs()

    idle_standby_wh(i_fields, grid_factor, discharged_raw, 1.0, 1.0, -1)

    # the documentation describes a returned value only, so all inputs stay zero
    np.testing.assert_array_equal(i_fields, np.zeros((N, N)))
    np.testing.assert_array_equal(grid_factor, np.zeros(N))
    np.testing.assert_array_equal(discharged_raw, np.zeros(N))


# NOT SETTLED: the layout and encoding of i_fields (standby power and its unit, battery index, "no battery" value) are not stated; which axis and columns hold each, so that the idle rules can be tested?
# NOT SETTLED: the meanings of grid_factor, discharged_raw and scale are not stated; how do they define "discharged", "to be charged from the grid" and a planned charge that "comes to nothing", and what does scale multiply?
