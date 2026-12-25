# Tests for Objective.reserve_wh.
# Coverage limit: these tests check only the documented "empty" result. The reserve
# values in Wh, the zeros where no reserve applies and the slots + 1 length are NOT
# tested, because the constructor of ReserveTargets and the form of required_percent
# are not documented. A pass is not evidence that the reserve values are correct.

import numpy as np
import pytest

from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.objective import Objective, ObjectiveSettings


def _problem(batteries, slots=4):
    return PlanningProblem(
        slot_duration_h=1.0,
        pv_wh=np.zeros(slots),
        load_wh=np.full(slots, 500.0),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
        batteries=batteries,
        inverters=tuple(
            InverterParams(max_power_w=5000.0, battery_index=i) for i in range(len(batteries))
        ),
    )


def _battery(**kwargs):
    return StorageParams(capacity_wh=10000.0, initial_soc_pct=50.0, **kwargs)


def _assert_empty(reserve):
    assert isinstance(reserve, np.ndarray)
    assert reserve.size == 0  # no battery has a reserve -> 0 entries, not slots + 1 zeros


@pytest.mark.parametrize("slots", [1, 4, 96])
def test_reserve_wh_is_empty_with_default_settings(slots):
    objective = Objective(_problem((_battery(),), slots=slots))

    _assert_empty(objective.reserve_wh(0))


def test_reserve_wh_is_empty_with_explicit_none_target():
    settings = ObjectiveSettings(reserve_targets=(None,))
    objective = Objective(_problem((_battery(),)), settings)

    _assert_empty(objective.reserve_wh(0))


@pytest.mark.parametrize("battery", [0, 1])
def test_reserve_wh_is_empty_for_each_of_two_batteries_without_reserve(battery):
    settings = ObjectiveSettings(reserve_targets=(None, None))
    objective = Objective(_problem((_battery(), _battery(min_soc_pct=10.0))), settings)

    _assert_empty(objective.reserve_wh(battery))


def test_reserve_wh_is_empty_with_min_soc_but_no_reserve_target():
    objective = Objective(_problem((_battery(min_soc_pct=20.0),)))

    _assert_empty(objective.reserve_wh(0))


def test_reserve_wh_is_empty_with_discharge_floor_but_no_reserve_target():
    # The floor belongs to the battery; the reserve comes from reserve_targets only.
    battery = _battery(discharge_floor_pct=(30.0, 30.0, 30.0, 30.0))
    objective = Objective(_problem((battery,)))

    _assert_empty(objective.reserve_wh(0))


# NOT SETTLED: how ReserveTargets is built and what required_percent holds is not given; is it a scalar or a series, with slots or slots + 1 values, and where is it imported from?
# NOT SETTLED: the Wh reference of required_percent is not given; is it a share of total capacity or of the range above min_soc_pct, and is the result stored energy or delivered AC energy?
