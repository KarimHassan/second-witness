"""Tests for ``to_budget``. THEY SKIP UNTIL ``build_plan`` IS FILLED IN.

The documentation does not say how ``plan`` is laid out (its keys, how months,
envelopes, holds or the budget type are stored). Rather than guess, the
scenarios are written in neutral terms and ``build_plan`` must translate them
into a real plan. A skipped run is NOT evidence that the function is correct.
"""

import pytest

from backend.services.actual_sync.available import to_budget


def build_plan(months, tracking=False):
    """Translate the neutral description into the plan dict ``to_budget`` reads.

    ``months`` is a chronological list of ``month(...)`` records; the first one
    has no history before it. All amounts are integers in the plan's unit.
    ``income``, ``assigned`` and ``held`` are positive amounts. ``balance`` is
    the envelope's end-of-month balance (negative means overspent); spending is
    whatever produces that balance. ``carryover`` is the envelope's flag.
    ``tracking`` selects a tracking budget instead of an envelope budget.

    Fill this in from the plan's documented format, not from the code under test.
    """
    pytest.skip("plan layout is not documented: implement build_plan()")


def month(name, income=0, envelopes=None, held=0):
    return {"month": name, "income": income, "envelopes": envelopes or {}, "held": held}


def env(assigned=0, balance=0, carryover=False):
    return {"assigned": assigned, "balance": balance, "carryover": carryover}


def test_single_month_is_income_less_assigned():
    plan = build_plan([
        month("2026-01", 500000, {"rent": env(200000, 0), "food": env(100000, 20000)}),
    ])
    result = to_budget(plan, "2026-01")
    assert result == 200000  # 0 + 500000 - (200000 + 100000)
    assert isinstance(result, int)


def test_assigning_more_than_available_is_negative():
    plan = build_plan([month("2026-01", 10000, {"food": env(25000, 25000)})])
    assert to_budget(plan, "2026-01") == -15000  # 10000 - 25000


def test_last_months_remainder_rolls_forward():
    plan = build_plan([
        month("2026-01", 500000, {"rent": env(300000, 0)}),
        month("2026-02", 400000, {"rent": env(450000, 0)}),
    ])
    assert to_budget(plan, "2026-01") == 200000  # 500000 - 300000
    assert to_budget(plan, "2026-02") == 150000  # 200000 + 400000 - 450000


def test_remainder_crosses_a_year_boundary():
    plan = build_plan([
        month("2025-12", 80000, {"food": env(30000, 0)}),
        month("2026-01", 10000, {"food": env(20000, 0)}),
    ])
    assert to_budget(plan, "2026-01") == 40000  # (80000 - 30000) + 10000 - 20000


def test_overspending_is_deducted_the_following_month_only():
    plan = build_plan([
        month("2026-01", 100000, {"food": env(60000, -15000)}),
        month("2026-02", 0, {"food": env(0, 0)}),
        month("2026-03", 0, {"food": env(0, 0)}),
    ])
    assert to_budget(plan, "2026-01") == 40000  # 100000 - 60000; own overspend not yet deducted
    assert to_budget(plan, "2026-02") == 25000  # 40000 - 15000
    assert to_budget(plan, "2026-03") == 25000  # 25000 - 0; not deducted twice


def test_overspending_with_carryover_is_not_deducted():
    plan = build_plan([
        month("2026-01", 100000, {"food": env(60000, -15000, True)}),
        month("2026-02", 0, {"food": env(0, -15000, True)}),
    ])
    assert to_budget(plan, "2026-02") == 40000  # 100000 - 60000; flagged -15000 stays in envelope


def test_only_unflagged_overspending_is_deducted():
    plan = build_plan([
        month("2026-01", 100000, {
            "food": env(30000, -5000),
            "car": env(20000, -7000, True),
            "fun": env(10000, 4000),
        }),
        month("2026-02", 0, {
            "food": env(0, 0),
            "car": env(0, -7000, True),
            "fun": env(0, 4000),
        }),
    ])
    # 100000 - 60000 = 40000; 40000 - 5000 = 35000 (positive balances add nothing)
    assert to_budget(plan, "2026-02") == 35000


def test_hold_reduces_this_month():
    plan = build_plan([month("2026-01", 100000, {"food": env(30000, 0)}, held=20000)])
    assert to_budget(plan, "2026-01") == 50000  # 100000 - 30000 - 20000


def test_earlier_hold_comes_back():
    plan = build_plan([
        month("2026-01", 100000, {"food": env(30000, 0)}, held=20000),
        month("2026-02", 0, {"food": env(10000, 0)}),
    ])
    assert to_budget(plan, "2026-02") == 60000  # 50000 left + 20000 returned - 10000


def test_only_the_current_months_hold_counts():
    plan = build_plan([
        month("2026-01", 100000, {"food": env(30000, 0)}, held=20000),
        month("2026-02", 0, {"food": env(10000, 0)}, held=25000),
        month("2026-03", 0, {"food": env(0, 0)}),
    ])
    assert to_budget(plan, "2026-02") == 35000  # 50000 + 20000 - 10000 - 25000
    assert to_budget(plan, "2026-03") == 60000  # 35000 + 25000 returned


def test_tracking_budget_has_no_to_budget():
    plan = build_plan([month("2026-01", 100000, {"food": env(30000, 0)})], tracking=True)
    assert to_budget(plan, "2026-01") is None


# NOT SETTLED: the layout of `plan` is not given (keys for months, income, assigned, balances, carryover, holds, budget type), so what structure should the function accept?
