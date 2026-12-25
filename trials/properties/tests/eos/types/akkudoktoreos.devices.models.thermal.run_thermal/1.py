# IMPORTANT: as delivered, every test here SKIPS, so this file is NOT evidence that
# run_thermal is correct. The layout of `data` (the D_* entries) was not provided,
# and inventing it would mean guessing. Fill in _device_case() from the device's
# documentation to enable the tests. They have not been run.
#
# Even when enabled, they check only the documented contract (start state, filled
# outputs, slot range, restart consistency, error slot). They do not check the
# thermal or electric values, which depend on the undocumented device model.

import numpy as np
import pytest

from akkudoktoreos.devices.models.thermal import run_thermal

SLOTS = 4


def _device_case():
    """Return (data, temperature0, heat_w, bad_heat_w) for a valid device.

    data: the D_* arrays of the device.
    temperature0: float array of shape (n,).
    heat_w: float array of shape (SLOTS,), all inside the operating table [W].
    bad_heat_w: one heat value outside the operating table [W].
    """
    pytest.skip("Layout of `data` (D_*) is not documented; run_thermal was not exercised")


def _run(data, start_slot, temperature0, previous_share, heat_w):
    count = len(heat_w) - start_slot
    # NaN prefill exposes any result element that is never written
    temperatures = np.full((count + 1, len(temperature0)), np.nan)
    electric_wh = np.full(count, np.nan)
    share = np.full(count, np.nan)
    code = run_thermal(
        data,
        start_slot,
        temperature0.copy(),
        previous_share,
        heat_w.copy(),
        temperatures,
        electric_wh,
        share,
    )
    return code, temperatures, electric_wh, share


@pytest.mark.parametrize("start_slot", [0, 2])
def test_valid_plan_fills_results_from_initial_temperature(start_slot):
    data, temperature0, heat_w, _ = _device_case()
    code, temperatures, electric_wh, share = _run(data, start_slot, temperature0, 0.0, heat_w)
    assert code == 0  # all heat values are inside the operating table
    # row 0 is the temperature at the start of start_slot
    np.testing.assert_allclose(temperatures[0], temperature0)
    assert np.isfinite(temperatures).all()  # (SLOTS - start_slot + 1, n) values written
    assert np.isfinite(electric_wh).all()  # SLOTS - start_slot values written
    assert np.isfinite(share).all()  # SLOTS - start_slot values written


def test_restart_from_intermediate_state_reproduces_tail():
    data, temperature0, heat_w, _ = _device_case()
    code, temperatures, electric_wh, share = _run(data, 0, temperature0, 0.0, heat_w)
    assert code == 0
    # state at slot 2 = temperatures[2], previous run share = share[1]
    code2, temperatures2, electric2, share2 = _run(data, 2, temperatures[2], share[1], heat_w)
    assert code2 == 0
    np.testing.assert_allclose(temperatures2, temperatures[2:])  # slots 2, 3 and the end state
    np.testing.assert_allclose(electric2, electric_wh[2:])  # slots 2, 3
    np.testing.assert_allclose(share2, share[2:])  # slots 2, 3


@pytest.mark.parametrize("bad_slot", [0, 2])
def test_heat_outside_table_returns_one_based_slot(bad_slot):
    data, temperature0, heat_w, bad_heat_w = _device_case()
    plan = heat_w.copy()
    plan[bad_slot] = bad_heat_w
    code, _, _, _ = _run(data, 0, temperature0, 0.0, plan)
    assert code == bad_slot + 1  # index 0 -> 1, index 2 -> 3


# NOT SETTLED: The entries, order, shapes and units of `data` (D_*) and the thermal and electric equations are not given; what are they?
# NOT SETTLED: When start_slot > 0, is the returned 1-based slot counted from the start of the horizon or from start_slot?
