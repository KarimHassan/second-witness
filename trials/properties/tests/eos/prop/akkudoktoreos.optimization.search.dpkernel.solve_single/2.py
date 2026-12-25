# WARNING: these tests SKIP as written. A skipped run is NOT evidence that solve_single is correct.
# The layout of `kern` (the K_* arrays) was not provided, and it was not guessed.
# To run them, implement _make_kern() below. The array shapes in _solve() are also
# assumptions, so check them against the implementation's callers.

import numpy as np
import pytest

from akkudoktoreos.optimization.search.dpkernel import MANDATORY, solve_single

SLOTS = 2


def _make_kern():
    """Return `kern` for one ideal storage with nodes 0, 1000 and 2000 Wh.

    Required physics: no losses, no self-discharge, no standby draw, no import or
    export limit, and an all-zero action means idle.
    """
    pytest.skip("NOT VERIFIED: the layout of `kern` (K_*) was not provided")


def _solve(
    *,
    load=(1000.0, 2000.0),
    pv=(0.0, 0.0),
    extra=(0.0,),
    valid=MANDATORY,
    end=(0.0, 0.0, 0.0),
    batteries=1,
    deadline=-1,
    target=0.0,
    penalty=0.0,
    flag_target=0.0,
    reserve=(),
    reserve_per_wh=0.0,
):
    kern = _make_kern()
    actions = len(extra)
    plans = [np.zeros((1, SLOTS)) for _ in range(5)]
    chosen = np.zeros((SLOTS, 4))
    result = solve_single(
        kern,
        0,  # storage
        batteries,
        np.array(pv, dtype=float),
        np.array(load, dtype=float),
        np.array([0.0002, 0.0003]),  # price [EUR/Wh]
        np.array([0.0001, 0.0001]),  # tariff [EUR/Wh]
        np.ones((1, SLOTS), dtype=np.bool_),
        np.full((1, SLOTS), 1000.0),  # soc_path
        *plans,
        np.array([0.0, 1000.0, 2000.0]),  # nodes
        np.array(end, dtype=float),
        np.zeros((SLOTS, actions, 4)),  # every action is idle
        np.full((SLOTS, actions), valid, dtype=np.int8),
        np.tile(np.array(extra, dtype=float), (SLOTS, 1)),
        0.0,  # low_wh
        2000.0,  # high_wh
        deadline,
        target,
        penalty,
        np.zeros((0, 2)),  # vehicle_value: none
        0.0,  # import_penalty_per_wh
        1000.0,  # soc_start
        flag_target,
        SLOTS,  # flag_last
        np.array(reserve, dtype=float),
        reserve_per_wh,
        chosen,
    )
    return result, chosen


def test_idle_storage_pays_for_the_load():
    result, _ = _solve()
    # 1000*0.0002 + 2000*0.0003 = 0.2 + 0.6 = 0.8
    assert result == pytest.approx(0.8)


def test_surplus_pv_is_credited_at_the_tariff():
    result, _ = _solve(load=(1000.0, 1000.0), pv=(3000.0, 3000.0))
    # export 2000 Wh per slot: -(2000*0.0001 + 2000*0.0001) = -0.4
    assert result == pytest.approx(-0.4)


def test_cheapest_extra_cost_is_chosen():
    result, _ = _solve(extra=(0.5, 0.2))
    # 0.8 + 2 slots * 0.2 = 1.2
    assert result == pytest.approx(1.2)


def test_end_value_of_the_final_node_is_added():
    result, _ = _solve(end=(0.0, -1.0, -2.0))
    # idle ends at 1000 Wh: 0.8 + (-1.0) = -0.2
    assert result == pytest.approx(-0.2)


def test_no_admissible_action_returns_inf():
    result, _ = _solve(valid=0)
    assert result == np.inf


def test_missed_vehicle_target_is_penalised():
    result, _ = _solve(batteries=0, deadline=1, target=1500.0, penalty=0.001)
    # 0.8 + (1500 - 1000)*0.001 = 1.3
    assert result == pytest.approx(1.3)


def test_missed_full_charge_target_is_penalised_once():
    result, _ = _solve(flag_target=1500.0, penalty=0.001)
    # highest SoC is 1000: 0.8 + 500*0.001 = 1.3
    assert result == pytest.approx(1.3)


def test_reserve_shortfall_at_end_of_horizon():
    result, _ = _solve(reserve=(0.0, 0.0, 1500.0), reserve_per_wh=0.001)
    # only the end entry is short: 0.8 + 500*0.001 = 1.3
    assert result == pytest.approx(1.3)


def test_reserve_below_soc_costs_nothing():
    result, _ = _solve(reserve=(500.0, 500.0, 500.0), reserve_per_wh=0.001)
    # SoC 1000 >= 500 at every slot start: 0.8 + 0 = 0.8
    assert result == pytest.approx(0.8)

# NOT SETTLED: the contents, order, shapes and units of the `kern` arrays are only referred to as `K_*`; what must a caller put in each entry?
# NOT SETTLED: the axis order of `available`, `soc_path` and the plan arrays, and the meaning of the four action columns, are not stated; what are they?
