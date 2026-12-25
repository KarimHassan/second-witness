import numpy as np
import pytest

from akkudoktoreos.devices.models.appliance import ApplianceParams
from akkudoktoreos.devices.models.inverter import InverterParams
from akkudoktoreos.devices.models.storage import StorageParams
from akkudoktoreos.optimization.kernel.problem import Plan, PlanningProblem
from akkudoktoreos.optimization.kernel.simulate import SimulationResult
from akkudoktoreos.optimization.solution import planned_import_w


def _build(
    *,
    base,
    pv=None,
    h=1.0,
    fraction=1.0,
    vehicle_wh=None,
    vehicle_level=None,
    vehicle_start_wh=None,
    rated_w=10000.0,
    capacity_wh=10000.0,
    battery_pv_wh=None,
    battery_grid_wh=None,
    appliance=None,
    start=-1,
    pinned=None,
):
    """Build a consistent problem, plan and simulation (all efficiencies are 1)."""
    base = np.array(base, dtype=float)
    n = len(base)
    zeros = np.zeros(n)
    pv = zeros.copy() if pv is None else np.array(pv, dtype=float)

    has_vehicle = vehicle_wh is not None
    has_battery = battery_pv_wh is not None or battery_grid_wh is not None
    nv = 1 if has_vehicle else 0
    nb = 1 if has_battery else 0

    veh = np.array(vehicle_wh, dtype=float).reshape(1, n) if has_vehicle else np.zeros((0, n))
    level = (
        np.array(vehicle_level, dtype=float).reshape(1, n) if has_vehicle else np.zeros((0, n))
    )
    bat_pv = np.zeros((nb, n))
    bat_grid = np.zeros((nb, n))
    if battery_pv_wh is not None:
        bat_pv[0] = battery_pv_wh
    if battery_grid_wh is not None:
        bat_grid[0] = battery_grid_wh
    bat_charge = bat_pv + bat_grid

    appliance_wh = zeros.copy()
    appliances = ()
    cycles = ()
    starts = np.zeros((0, 1), dtype=int)
    if appliance is not None:
        appliances = (ApplianceParams(run_energy_wh=appliance, pinned_load_wh=pinned),)
        cycles = (1,)
        starts = np.array([[start]], dtype=int)
        if start >= 0:
            for i, energy in enumerate(appliance):
                if start + i < n:
                    appliance_wh[start + i] += energy
        if pinned is not None:
            appliance_wh += np.array(pinned, dtype=float)

    load = base + appliance_wh + veh.sum(axis=0) + bat_grid.sum(axis=0)
    net = load + bat_pv.sum(axis=0) - pv
    grid_import = np.maximum(net, 0.0)
    grid_export = np.maximum(-net, 0.0)

    vehicles = ()
    veh_soc = np.zeros((nv, n))
    veh_final = np.zeros(nv)
    if has_vehicle:
        initial = vehicle_start_wh if vehicle_start_wh is not None else 0.0
        vehicles = (
            StorageParams(
                capacity_wh=capacity_wh,
                initial_soc_pct=100.0 * initial / capacity_wh,
                charging_efficiency=1.0,
                discharging_efficiency=1.0,
                max_charge_power_w=rated_w,
                max_discharge_power_w=0.0,
                is_vehicle=True,
            ),
        )
        veh_soc[0] = initial + np.concatenate(([0.0], np.cumsum(veh[0])[:-1]))
        veh_final[0] = initial + veh[0].sum()

    batteries = ()
    inverters = ()
    bat_soc = np.zeros((nb, n))
    bat_final = np.zeros(nb)
    if has_battery:
        batteries = (
            StorageParams(
                capacity_wh=100000.0,
                charging_efficiency=1.0,
                discharging_efficiency=1.0,
                max_charge_power_w=20000.0,
            ),
        )
        inverters = (InverterParams(max_power_w=50000.0, battery_index=0),)
        bat_soc[0] = np.concatenate(([0.0], np.cumsum(bat_charge[0])[:-1]))
        bat_final[0] = bat_charge[0].sum()

    durations = np.full(n, h)
    durations[0] = h * fraction

    problem = PlanningProblem(
        slot_duration_h=h,
        pv_wh=pv,
        load_wh=base,
        import_price_per_wh=np.full(n, 0.0003),
        feed_in_tariff_per_wh=np.full(n, 0.00008),
        batteries=batteries,
        vehicles=vehicles,
        inverters=inverters,
        appliances=appliances,
        appliance_cycles=cycles,
        first_slot_fraction=fraction,
    )
    plan = Plan(
        battery_grid_charge=(bat_grid > 0).astype(float),
        battery_discharge_limit=np.zeros((nb, n)),
        battery_pv_charge=np.ones((nb, n)),
        battery_export=np.zeros((nb, n)),
        vehicle_charge=level,
        appliance_starts=starts,
    )
    charge = np.vstack([bat_charge, veh])
    simulation = SimulationResult(
        start_slot=0,
        load_wh=load,
        grid_import_wh=grid_import,
        grid_export_wh=grid_export,
        cost_eur=grid_import * 0.0003,
        revenue_eur=grid_export * 0.00008,
        losses_wh=zeros.copy(),
        appliance_wh=appliance_wh,
        import_price_per_wh=np.full(n, 0.0003),
        feed_in_tariff_per_wh=np.full(n, 0.00008),
        import_excess_wh=zeros.copy(),
        export_curtailed_wh=zeros.copy(),
        energy_balance_residual_wh=zeros.copy(),
        vehicle_loss_wh=zeros.copy(),
        soc_pct=bat_soc / 100000.0 * 100.0,
        vehicle_soc_pct=veh_soc / capacity_wh * 100.0,
        soc_wh=np.vstack([bat_soc, veh_soc]),
        battery_power_w=bat_charge / durations,
        battery_discharge_ac_wh=np.zeros((nb, n)),
        battery_pv_charge_wh=bat_pv,
        battery_grid_charge_ac_wh=bat_grid,
        vehicle_power_w=veh / durations,
        charge_raw_wh=charge,
        charge_stored_wh=charge.copy(),
        discharge_raw_wh=np.zeros((nb + nv, n)),
        discharge_dc_wh=np.zeros((nb + nv, n)),
        final_soc_wh=np.concatenate([bat_final, veh_final]),
        total_cost_eur=float(grid_import.sum() * 0.0003),
        total_revenue_eur=float(grid_export.sum() * 0.00008),
        total_balance_eur=float(grid_import.sum() * 0.0003 - grid_export.sum() * 0.00008),
        total_losses_wh=0.0,
        total_import_excess_wh=0.0,
        total_export_curtailed_wh=0.0,
    )
    return problem, plan, simulation


def _check(expected, **kwargs):
    result = planned_import_w(*_build(**kwargs))
    assert result == pytest.approx(np.array(expected, dtype=float))


def test_mean_import_hourly_slots():
    # 500 Wh / 1 h = 500 W; 1200 Wh / 1 h = 1200 W; PV surplus gives 0 W import
    _check([500.0, 1200.0, 0.0], base=[500, 1200, 300], pv=[0, 0, 900])


def test_mean_import_quarter_hour_slots():
    # 250 Wh / 0.25 h = 1000 W; (400 - 100) Wh / 0.25 h = 1200 W
    _check([1000.0, 1200.0], base=[250, 400], pv=[0, 100], h=0.25)


def test_mean_import_partial_first_slot():
    # slot 0: 200 Wh / (1 h * 0.5) = 400 W; slot 1: 600 Wh / 1 h = 600 W
    _check([400.0, 600.0], base=[200, 600], fraction=0.5)


def test_battery_grid_charge_is_part_of_mean_import():
    # (500 + 2000) Wh / 1 h = 2500 W; 500 W
    _check([2500.0, 500.0], base=[500, 500], battery_grid_wh=[2000, 0])


def test_vehicle_charging_whole_slot_keeps_mean_import():
    # not full: 1000 Wh + 10000 Wh = 11000 Wh / 1 h = 11000 W
    _check(
        [11000.0],
        base=[1000],
        vehicle_wh=[10000],
        vehicle_level=[1.0],
        capacity_wh=50000.0,
    )


def test_vehicle_full_after_part_of_slot_counts_rated_power():
    # 2000 Wh room left; base 1000 W + 1.0 * 10000 W = 11000 W; slot 1: 1000 W
    _check(
        [11000.0, 1000.0],
        base=[1000, 1000],
        vehicle_wh=[2000, 0],
        vehicle_level=[1.0, 0.0],
        vehicle_start_wh=8000.0,
    )


def test_vehicle_full_uses_planned_level_quarter_hour():
    # base 250 Wh / 0.25 h = 1000 W; vehicle 0.5 * 8000 W = 4000 W; sum 5000 W
    _check(
        [5000.0],
        base=[250],
        h=0.25,
        vehicle_wh=[400],
        vehicle_level=[0.5],
        vehicle_start_wh=9600.0,
        rated_w=8000.0,
    )


def test_vehicle_full_in_later_slot():
    # slot 0: 500 + 5000 = 5500 W (0.5 * 10000, not full: 2000 + 5000 = 7000 Wh)
    # slot 1: room 3000 Wh of 5000 Wh; 500 + 0.5 * 10000 = 5500 W
    _check(
        [5500.0, 5500.0],
        base=[500, 500],
        vehicle_wh=[5000, 3000],
        vehicle_level=[0.5, 0.5],
        vehicle_start_wh=2000.0,
    )


def test_vehicle_correction_counts_fed_in_pv_surplus():
    # 500 W base + 10000 W vehicle - 4000 W PV = 6500 W (mean import would be 0)
    _check(
        [6500.0],
        base=[500],
        pv=[4000],
        vehicle_wh=[2000],
        vehicle_level=[1.0],
        vehicle_start_wh=8000.0,
    )


def test_vehicle_correction_counts_pv_stored_in_battery():
    # 500 + 10000 - 4000 = 6500 W; the 1000 Wh stored and 500 Wh fed in both count
    _check(
        [6500.0],
        base=[500],
        pv=[4000],
        battery_pv_wh=[1000],
        vehicle_wh=[2000],
        vehicle_level=[1.0],
        vehicle_start_wh=8000.0,
    )


def test_vehicle_correction_with_large_surplus_is_not_negative():
    # 500 + 10000 - 20000 = -9500 W, no import: 0 W
    _check(
        [0.0],
        base=[500],
        pv=[20000],
        vehicle_wh=[2000],
        vehicle_level=[1.0],
        vehicle_start_wh=8000.0,
    )


def test_appliance_started_in_running_first_slot():
    # base 200 Wh / 0.5 h = 400 W; appliance 1000 Wh / 1 h = 1000 W; sum 1400 W
    # slot 1: (300 + 500) Wh / 1 h = 800 W
    _check(
        [1400.0, 800.0],
        base=[200, 300],
        fraction=0.5,
        appliance=(1000.0, 500.0),
        start=0,
    )


def test_appliance_correction_counts_pv_surplus():
    # (100 - 500) Wh / 0.5 h = -800 W; + 1000 Wh / 1 h = 1000 W; sum 200 W
    _check(
        [200.0],
        base=[100],
        pv=[500],
        fraction=0.5,
        appliance=(1000.0,),
        start=0,
    )


def test_appliance_correction_counts_pv_stored_in_battery():
    # (100 - 500) Wh / 0.5 h + 1000 W = 200 W, although 300 Wh of PV are stored
    _check(
        [200.0],
        base=[100],
        pv=[500],
        battery_pv_wh=[300],
        fraction=0.5,
        appliance=(1000.0,),
        start=0,
    )


def test_appliance_started_in_whole_first_slot():
    # fraction 1: (200 + 1000) Wh / 1 h = 1200 W
    _check([1200.0], base=[200], appliance=(1000.0,), start=0)


def test_appliance_started_later_keeps_mean_import():
    # slot 0: 200 Wh / 0.5 h = 400 W; slot 1: (300 + 1000) Wh / 1 h = 1300 W
    _check(
        [400.0, 1300.0],
        base=[200, 300],
        fraction=0.5,
        appliance=(1000.0,),
        start=1,
    )


def test_pinned_appliance_load_is_not_a_started_cycle():
    # run in progress: (200 + 400) Wh / 0.5 h = 1200 W; slot 1: 300 W
    _check(
        [1200.0, 300.0],
        base=[200, 300],
        fraction=0.5,
        appliance=(1000.0,),
        pinned=(400.0, 0.0),
        start=-1,
    )

# NOT SETTLED: whether the returned array covers the whole horizon or only the simulated slots from start_slot on: which length and indexing should it have when start_slot > 0?
