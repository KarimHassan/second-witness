import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import Objective, ObjectiveSettings

SLOTS = 4


def make_problem(batteries):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.array([0.0, 500.0, 1000.0, 0.0]),
        load_wh=np.array([300.0, 300.0, 300.0, 300.0]),
        import_price_per_wh=np.full(SLOTS, 0.0003),
        feed_in_tariff_per_wh=np.full(SLOTS, 0.00008),
        batteries=batteries,
        inverters=tuple(
            InverterParams(max_power_w=5000.0, battery_index=i) for i in range(len(batteries))
        ),
    )


def make_battery(**kwargs):
    values = {"capacity_wh": 10000.0, "initial_soc_pct": 50.0, "min_soc_pct": 10.0}
    values.update(kwargs)
    return StorageParams(**values)


def assert_empty_array(value):
    assert isinstance(value, np.ndarray)
    # No battery has a reserve, so the documented result has 0 elements (not SLOTS + 1 = 5 zeros).
    assert value.size == 0


def test_reserve_wh_is_empty_with_default_settings():
    # settings=None is documented as "no targets".
    objective = Objective(make_problem((make_battery(),)))

    assert_empty_array(objective.reserve_wh(0))


def test_reserve_wh_is_empty_with_default_settings_object():
    objective = Objective(make_problem((make_battery(),)), ObjectiveSettings())

    assert_empty_array(objective.reserve_wh(0))


def test_reserve_wh_is_empty_when_reserve_target_is_none():
    objective = Objective(
        make_problem((make_battery(),)),
        ObjectiveSettings(reserve_targets=(None,)),
    )

    assert_empty_array(objective.reserve_wh(0))


@pytest.mark.parametrize("battery", [0, 1])
def test_reserve_wh_is_empty_for_each_of_two_batteries_without_reserve(battery):
    objective = Objective(
        make_problem((make_battery(), make_battery(capacity_wh=5000.0))),
        ObjectiveSettings(reserve_targets=(None, None)),
    )

    assert_empty_array(objective.reserve_wh(battery))


def test_reserve_wh_does_not_count_discharge_floor_as_reserve():
    # The floor belongs to the battery; only ReserveTargets.required_percent counts here.
    floored = make_battery(discharge_floor_pct=(30.0,) * SLOTS)
    objective = Objective(
        make_problem((floored,)),
        ObjectiveSettings(reserve_targets=(None,)),
    )

    assert_empty_array(objective.reserve_wh(0))


def test_reserve_wh_agrees_with_has_reserve_when_there_is_none():
    objective = Objective(make_problem((make_battery(),)))

    assert objective.has_reserve is False
    assert_empty_array(objective.reserve_wh(0))


# NOT SETTLED: non-zero reserves, zeros for a battery without one and the SLOTS + 1 length are UNTESTED because ReserveTargets' constructor and required_percent are not given; is it a scalar or a series, how is it indexed, and what applies after the last slot?
# NOT SETTLED: the conversion of required_percent to Wh is not stated; is it a share of capacity_wh counted from 0 % or from min_soc_pct, limited by max_soc_pct or not, and in stored (DC) or delivered (AC) Wh?
