import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import Objective, ObjectiveSettings

# Scope: the documentation gives no formula for the break-even penalty, so these
# tests do NOT verify its absolute value. They check only the stated properties:
# one value per slot, in EUR, and scaled by ac_break_even_factor (0 = off).
# The scaling tests would also pass for an implementation that always returns zeros.

# Each case is (import prices [EUR/Wh], slot duration [h], first slot fraction).
CASES = {
    "hourly_cheap_then_expensive": ([0.0001] * 12 + [0.0004] * 12, 1.0, 1.0),
    "hourly_expensive_then_cheap": ([0.0004] * 12 + [0.0001] * 12, 1.0, 1.0),
    "hourly_flat": ([0.0003] * 24, 1.0, 1.0),
    "quarter_hourly_partial_first_slot": (list(np.linspace(0.0001, 0.0005, 96)), 0.25, 0.5),
    "short_horizon": ([0.0002, 0.0005, 0.0003], 1.0, 1.0),
}


def make_problem(prices, slot_duration_h, first_slot_fraction):
    slots = len(prices)
    return PlanningProblem(
        slot_duration_h=slot_duration_h,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, 500.0 * slot_duration_h),
        import_price_per_wh=np.array(prices, dtype=float),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        batteries=(
            StorageParams(
                capacity_wh=10000.0,
                initial_soc_pct=20.0,
                charging_efficiency=0.9,
                discharging_efficiency=0.9,
                lcos_per_kwh=0.05,
            ),
        ),
        inverters=(
            InverterParams(
                max_power_w=5000.0,
                battery_index=0,
                dc_to_ac_efficiency=0.95,
                ac_to_dc_efficiency=0.95,
            ),
        ),
        first_slot_fraction=first_slot_fraction,
    )


def penalty(case, **settings):
    objective = Objective(make_problem(*CASES[case]), ObjectiveSettings(**settings))
    return np.asarray(objective.break_even_cost_per_level(0), dtype=float)


@pytest.mark.parametrize("case", CASES)
def test_returns_one_finite_value_per_slot(case):
    result = penalty(case)
    slots = len(CASES[case][0])  # one price per slot
    assert result.shape == (slots,)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("case", CASES)
def test_factor_zero_switches_penalty_off(case):
    result = penalty(case, ac_break_even_factor=0.0)
    slots = len(CASES[case][0])
    # 0 * penalty = 0 EUR in every slot
    np.testing.assert_array_equal(result, np.zeros(slots))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("factor", [0.5, 2.0, 7.5])
def test_factor_multiplies_penalty(case, factor):
    base = penalty(case, ac_break_even_factor=1.0)
    scaled = penalty(case, ac_break_even_factor=factor)
    # expected = factor * penalty at factor 1
    np.testing.assert_allclose(scaled, factor * base, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_default_factor_is_one(case):
    default = penalty(case)
    explicit = penalty(case, ac_break_even_factor=1.0)
    # default multiplier is 1.0, so expected = 1.0 * penalty
    np.testing.assert_allclose(default, explicit, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("case", CASES)
def test_repeated_calls_return_same_values(case):
    objective = Objective(make_problem(*CASES[case]), ObjectiveSettings())
    first = np.array(objective.break_even_cost_per_level(0), dtype=float, copy=True)
    second = np.asarray(objective.break_even_cost_per_level(0), dtype=float)
    # same problem and settings, so the same per-slot penalty
    np.testing.assert_array_equal(first, second)


# NOT SETTLED: no formula is given for the break-even penalty; how is it computed from import prices, efficiencies and LCOS, and which later price or value is charging compared against?
# NOT SETTLED: "level 1.0" names no power; is it the battery's rated charge power or the inverter's AC limit, measured on the AC or DC side, and is slot 0 scaled by first_slot_fraction?
