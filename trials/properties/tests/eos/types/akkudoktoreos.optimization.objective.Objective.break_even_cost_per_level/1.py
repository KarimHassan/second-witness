import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import Objective, ObjectiveSettings

# The documentation of break_even_cost_per_level gives no formula for the penalty.
# These tests therefore check only the stated shape, unit-independent multiplier
# behaviour and sign of a penalty. They do NOT verify the magnitude of the values,
# and an implementation returning all zeros would satisfy them.


def make_problem(slots=24, slot_duration_h=1.0):
    # Cheap first half, expensive second half: prices in EUR/Wh.
    price = np.where(np.arange(slots) < slots // 2, 0.00020, 0.00040)
    return PlanningProblem(
        slot_duration_h=slot_duration_h,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, 500.0 * slot_duration_h),
        import_price_per_wh=price,
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        batteries=(
            StorageParams(
                capacity_wh=10000.0,
                initial_soc_pct=20.0,
                charging_efficiency=0.9,
                discharging_efficiency=0.9,
                max_charge_power_w=5000.0,
                max_discharge_power_w=5000.0,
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
    )


def penalty(factor, slots=24, slot_duration_h=1.0):
    settings = ObjectiveSettings(ac_break_even_factor=factor)
    objective = Objective(make_problem(slots, slot_duration_h), settings)
    return np.asarray(objective.break_even_cost_per_level(0), dtype=float)


@pytest.mark.parametrize("slots, slot_duration_h", [(24, 1.0), (96, 0.25), (48, 0.5)])
def test_one_finite_value_per_slot(slots, slot_duration_h):
    values = penalty(1.0, slots, slot_duration_h)

    assert values.shape == (slots,)  # "per slot": one entry for each of the slots
    assert np.all(np.isfinite(values))  # an amount in EUR for ordinary inputs


def test_penalty_is_never_a_reward():
    values = penalty(1.0)

    assert np.all(values >= 0.0)  # a penalty is a cost, so it is not below 0 EUR


@pytest.mark.parametrize("slots, slot_duration_h", [(24, 1.0), (96, 0.25)])
def test_factor_zero_switches_penalty_off(slots, slot_duration_h):
    values = penalty(0.0, slots, slot_duration_h)

    # "0 switches it off": 0 * penalty = 0 EUR in every slot
    np.testing.assert_allclose(values, np.zeros(slots), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.5])
def test_factor_multiplies_the_penalty(factor):
    base = penalty(1.0)
    scaled = penalty(factor)

    # "Multiplier of the break-even penalty": value(factor) = factor * value(1.0)
    np.testing.assert_allclose(scaled, factor * base, rtol=1e-9, atol=1e-12)


def test_default_factor_is_one():
    default = np.asarray(
        Objective(make_problem(), ObjectiveSettings()).break_even_cost_per_level(0),
        dtype=float,
    )

    # documented default ac_break_even_factor = 1.0, so default = 1.0 * penalty
    np.testing.assert_allclose(default, penalty(1.0), rtol=1e-12, atol=1e-12)


def test_repeated_calls_return_the_same_values():
    objective = Objective(make_problem(), ObjectiveSettings())
    first = np.array(objective.break_even_cost_per_level(0), dtype=float)
    second = np.array(objective.break_even_cost_per_level(0), dtype=float)

    # same problem and settings, so the same penalty in EUR
    np.testing.assert_array_equal(first, second)


# NOT SETTLED: no formula for the break-even penalty is given (reference price, which later slots count, efficiencies, LCOS, energy at level 1.0), so what EUR value should each slot have?
# NOT SETTLED: with first_slot_fraction below 1, should the value of slot 0 be reduced to the remaining part of the slot, or be that of a full slot?
