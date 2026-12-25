import numpy as np
import pytest

from akkudoktoreos.devices.models.appliance import ApplianceParams
from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import SimulationResult
from akkudoktoreos.optimization.solution import planned_import_w


def vehicle(capacity_wh=10000.0, initial_soc_pct=80.0):
    # Ideal efficiency, so that grid-side and stored energy are the same.
    return StorageParams(
        capacity_wh=capacity_wh,
        initial_soc_pct=initial_soc_pct,
        charging_efficiency=1.0,
        discharging_efficiency=1.0,
        max_charge_power_w=11000.0,
        max_discharge_power_w=0.0,
        charge_rates=(0.0, 0.5, 1.0),
        is_vehicle=True,
    )


def house_battery():
    return StorageParams(
        capacity_wh=20000.0,
        initial_soc_pct=10.0,
        charging_efficiency=1.0,
        discharging_efficiency=1.0,
        max_charge_power_w=5000.0,
        max_discharge_power_w=5000.0,
        charge_rates=(0.0, 0.5, 1.0),
    )


def make_case(
    load_wh,
    pv_wh=None,
    dt=1.0,
    fraction=1.0,
    vehicles=(),
    vehicle_levels=None,
    vehicle_wh=None,
    batteries=(),
    battery_pv_wh=None,
    battery_grid_wh=None,
    battery_grid_level=None,
    appliances=(),
    starts=(),
    appliance_wh=None,
):
    """Build a problem, a plan and a hand-computed, consistent simulation result."""
    load = np.array(load_wh, dtype=float)
    slots = load.size
    pv = np.zeros(slots) if pv_wh is None else np.array(pv_wh, dtype=float)
    nb, nv = len(batteries), len(vehicles)

    def table(values, rows):
        if values is None:
            return np.zeros((rows, slots))
        return np.array(values, dtype=float).reshape(rows, slots)

    veh = table(vehicle_wh, nv)
    levels = table(vehicle_levels, nv)
    bat_pv = table(battery_pv_wh, nb)
    bat_grid = table(battery_grid_wh, nb)
    grid_level = table(battery_grid_level, nb)
    app = np.zeros(slots) if appliance_wh is None else np.array(appliance_wh, dtype=float)

    price = np.full(slots, 0.0003)
    tariff = np.full(slots, 0.00008)
    inverters = (InverterParams(max_power_w=50000.0, battery_index=0 if nb else None),)

    problem = PlanningProblem(
        slot_duration_h=dt,
        pv_wh=pv,
        load_wh=load,
        import_price_per_wh=price,
        feed_in_tariff_per_wh=tariff,
        batteries=tuple(batteries),
        vehicles=tuple(vehicles),
        inverters=inverters,
        appliances=tuple(appliances),
        appliance_cycles=(1,) * len(appliances),
        first_slot_fraction=fraction,
    )

    start_array = np.array(starts, dtype=int).reshape(len(appliances), 1)
    plan = Plan(
        battery_grid_charge=grid_level,
        battery_discharge_limit=np.zeros((nb, slots)),
        battery_pv_charge=np.ones((nb, slots)),
        battery_export=np.zeros((nb, slots)),
        vehicle_charge=levels,
        appliance_starts=start_array,
    )

    total_load = load + app + veh.sum(axis=0) + bat_grid.sum(axis=0)
    net = total_load + bat_pv.sum(axis=0) - pv
    grid_import = np.maximum(net, 0.0)
    grid_export = np.maximum(-net, 0.0)

    charged = np.vstack([bat_pv + bat_grid, veh])
    devices = tuple(batteries) + tuple(vehicles)
    soc_wh = np.zeros((nb + nv, slots))
    final_soc = np.zeros(nb + nv)
    soc_pct = np.zeros((nb + nv, slots))
    for i, device in enumerate(devices):
        start = device.capacity_wh * device.initial_soc_pct / 100.0
        soc_wh[i] = start + np.concatenate(([0.0], np.cumsum(charged[i])[:-1]))
        final_soc[i] = start + charged[i].sum()
        soc_pct[i] = soc_wh[i] / device.capacity_wh * 100.0

    hours = np.full(slots, dt)
    hours[0] = dt * fraction
    zeros = np.zeros(slots)
    cost = grid_import * price
    revenue = grid_export * tariff

    simulation = SimulationResult(
        start_slot=0,
        load_wh=total_load,
        grid_import_wh=grid_import,
        grid_export_wh=grid_export,
        cost_eur=cost,
        revenue_eur=revenue,
        losses_wh=zeros.copy(),
        appliance_wh=app,
        import_price_per_wh=price,
        feed_in_tariff_per_wh=tariff,
        import_excess_wh=zeros.copy(),
        export_curtailed_wh=zeros.copy(),
        energy_balance_residual_wh=zeros.copy(),
        vehicle_loss_wh=zeros.copy(),
        soc_pct=soc_pct[:nb],
        vehicle_soc_pct=soc_pct[nb:],
        soc_wh=soc_wh,
        battery_power_w=(bat_pv + bat_grid) / hours,
        battery_discharge_ac_wh=np.zeros((nb, slots)),
        battery_pv_charge_wh=bat_pv,
        battery_grid_charge_ac_wh=bat_grid,
        vehicle_power_w=veh / hours,
        charge_raw_wh=charged,
        charge_stored_wh=charged.copy(),
        discharge_raw_wh=np.zeros((nb + nv, slots)),
        discharge_dc_wh=np.zeros((nb + nv, slots)),
        final_soc_wh=final_soc,
        total_cost_eur=float(cost.sum()),
        total_revenue_eur=float(revenue.sum()),
        total_balance_eur=float(cost.sum() - revenue.sum()),
        total_losses_wh=0.0,
        total_import_excess_wh=0.0,
        total_export_curtailed_wh=0.0,
    )
    return problem, plan, simulation


def check(case, expected):
    result = planned_import_w(*case)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-6)


def test_uncorrected_slots_are_mean_import():
    case = make_case(load_wh=[500.0, 1200.0, 300.0])
    # 500 Wh / 1 h; 1200 Wh / 1 h; 300 Wh / 1 h
    check(case, [500.0, 1200.0, 300.0])


def test_quarter_hour_slots_convert_energy_to_power():
    case = make_case(load_wh=[125.0, 300.0], dt=0.25)
    # 125 / 0.25 = 500; 300 / 0.25 = 1200
    check(case, [500.0, 1200.0])


def test_uncorrected_pv_surplus_gives_zero_import():
    case = make_case(load_wh=[500.0, 500.0], pv_wh=[2000.0, 100.0])
    # slot 0: surplus, import 0; slot 1: 500 - 100 = 400
    check(case, [0.0, 400.0])


def test_partial_first_slot_uses_part_still_ahead():
    case = make_case(load_wh=[250.0, 500.0], fraction=0.5)
    # 250 / (1 * 0.5) = 500; 500 / 1 = 500
    check(case, [500.0, 500.0])


def test_battery_grid_charging_is_part_of_import():
    case = make_case(
        load_wh=[500.0],
        batteries=(house_battery(),),
        battery_grid_wh=[[2500.0]],
        battery_grid_level=[[0.5]],
    )
    # 500 + 0.5 * 5000 * 1 h = 3000 Wh over 1 h
    check(case, [3000.0])


def test_vehicle_charging_whole_slot_is_not_corrected():
    case = make_case(
        load_wh=[500.0],
        vehicles=(vehicle(capacity_wh=60000.0, initial_soc_pct=10.0),),
        vehicle_levels=[[0.5]],
        vehicle_wh=[[5500.0]],
    )
    # 500 + 0.5 * 11000 = 6000
    check(case, [6000.0])


def test_vehicle_full_within_slot_counts_rated_power():
    case = make_case(
        load_wh=[500.0, 500.0],
        vehicles=(vehicle(),),
        vehicle_levels=[[1.0, 1.0]],
        vehicle_wh=[[2000.0, 0.0]],  # room: 10000 * 20 % = 2000 Wh
    )
    # slot 0: 500 + 1.0 * 11000 = 11500; slot 1: already full, 500
    check(case, [11500.0, 500.0])


def test_vehicle_full_within_slot_uses_planned_level():
    case = make_case(
        load_wh=[500.0],
        vehicles=(vehicle(),),
        vehicle_levels=[[0.5]],
        vehicle_wh=[[2000.0]],
    )
    # 500 + 0.5 * 11000 = 6000
    check(case, [6000.0])


def test_vehicle_full_within_quarter_hour_slot():
    case = make_case(
        load_wh=[125.0],
        dt=0.25,
        vehicles=(vehicle(initial_soc_pct=90.0),),
        vehicle_levels=[[1.0]],
        vehicle_wh=[[1000.0]],  # room 1000 Wh < 11000 * 0.25 = 2750 Wh
    )
    # 125 / 0.25 + 11000 = 11500
    check(case, [11500.0])


def test_vehicle_full_within_partial_first_slot():
    case = make_case(
        load_wh=[250.0],
        fraction=0.5,
        vehicles=(vehicle(),),
        vehicle_levels=[[1.0]],
        vehicle_wh=[[2000.0]],  # room 2000 Wh < 11000 * 0.5 = 5500 Wh
    )
    # 250 / 0.5 + 11000 = 11500
    check(case, [11500.0])


def test_full_vehicle_correction_counts_fed_in_surplus():
    case = make_case(
        load_wh=[500.0],
        pv_wh=[3000.0],  # export 3000 - 500 - 2000 = 500 Wh
        vehicles=(vehicle(),),
        vehicle_levels=[[1.0]],
        vehicle_wh=[[2000.0]],
    )
    # 500 + 11000 - 3000 = 8500
    check(case, [8500.0])


def test_full_vehicle_correction_counts_stored_surplus():
    case = make_case(
        load_wh=[500.0],
        pv_wh=[3000.0],
        vehicles=(vehicle(),),
        vehicle_levels=[[1.0]],
        vehicle_wh=[[2000.0]],
        batteries=(house_battery(),),
        battery_pv_wh=[[500.0]],  # the surplus is stored, not fed in
    )
    # 500 + 11000 - 3000 = 8500
    check(case, [8500.0])


def test_only_the_full_vehicle_is_corrected():
    case = make_case(
        load_wh=[500.0],
        vehicles=(vehicle(), vehicle(capacity_wh=60000.0, initial_soc_pct=10.0)),
        vehicle_levels=[[1.0], [0.5]],
        vehicle_wh=[[2000.0], [5500.0]],
    )
    # 500 + 11000 + 5500 = 17000
    check(case, [17000.0])


def appliance():
    return ApplianceParams(run_energy_wh=(1000.0, 400.0))


def test_cycle_started_in_running_first_slot_counts_over_whole_slot():
    case = make_case(
        load_wh=[250.0, 500.0],
        fraction=0.5,
        appliances=(appliance(),),
        starts=[0],
        appliance_wh=[1000.0, 400.0],
    )
    # slot 0: 250 / 0.5 + 1000 / 1 = 1500; slot 1: 500 + 400 = 900
    check(case, [1500.0, 900.0])


def test_started_cycle_correction_counts_pv():
    case = make_case(
        load_wh=[250.0],
        pv_wh=[100.0],
        fraction=0.5,
        appliances=(appliance(),),
        starts=[0],
        appliance_wh=[1000.0],
    )
    # (250 - 100) / 0.5 + 1000 = 1300
    check(case, [1300.0])


def test_started_cycle_correction_counts_pv_surplus_over_base_load():
    case = make_case(
        load_wh=[250.0],
        pv_wh=[600.0],
        fraction=0.5,
        appliances=(appliance(),),
        starts=[0],
        appliance_wh=[1000.0],
    )
    # (250 - 600) / 0.5 + 1000 = 300
    check(case, [300.0])


def test_cycle_in_whole_first_slot():
    case = make_case(
        load_wh=[500.0, 500.0],
        appliances=(appliance(),),
        starts=[0],
        appliance_wh=[1000.0, 400.0],
    )
    # 500 + 1000 = 1500; 500 + 400 = 900
    check(case, [1500.0, 900.0])


def test_cycle_starting_later_is_not_corrected():
    case = make_case(
        load_wh=[250.0, 500.0],
        fraction=0.5,
        appliances=(appliance(),),
        starts=[1],
        appliance_wh=[0.0, 1000.0],
    )
    # 250 / 0.5 = 500; 500 + 1000 = 1500
    check(case, [500.0, 1500.0])


def test_cycle_not_run_is_not_corrected():
    case = make_case(
        load_wh=[250.0, 500.0],
        fraction=0.5,
        appliances=(appliance(),),
        starts=[-1],
    )
    # 250 / 0.5 = 500; 500 / 1 = 500
    check(case, [500.0, 500.0])


# NOT SETTLED: whether the result covers only the simulated slots or the whole horizon when start_slot > 0 is not stated; what length and indexing should it have?
# NOT SETTLED: a corrected slot whose PV surplus exceeds the corrected load has a negative net exchange; should the result be negative or clipped to zero?
