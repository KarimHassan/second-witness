# The documentation does not define the layout of `plan` (keys, signs, or how carryover,
# holds and tracking budgets are recorded). So that no result rests on a guessed layout,
# build_plan() is left unfilled and every test that needs it SKIPS. A skip is not a pass:
# as written, this file gives no evidence that to_budget is correct.
# To run the tests, implement build_plan() from the real plan schema.
#
# build_plan() takes months in chronological order. All amounts are positive magnitudes
# in the plan's integer unit:
#   month     "YYYY-MM"
#   income    income received in the month
#   envelopes {name: {"assigned": int, "spent": int, "carryover": bool}}
#   hold      money held in this month for later

import pytest

from backend.services.actual_sync.available import to_budget


def build_plan(months, *, tracking=False):
    pytest.skip("plan schema is not documented; implement build_plan()")


def env(assigned=0, spent=0, carryover=False):
    return {"assigned": assigned, "spent": spent, "carryover": carryover}


def mon(month, income=0, envelopes=None, hold=0):
    return {"month": month, "income": income, "envelopes": envelopes or {}, "hold": hold}


def test_income_less_assigned():
    plan = build_plan([mon("2026-01", 1000, {"food": env(assigned=300)})])
    assert to_budget(plan, "2026-01") == 700  # 0 + 1000 - 300


def test_assigned_is_summed_over_envelopes():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300), "rent": env(assigned=500)})
    ])
    assert to_budget(plan, "2026-01") == 200  # 1000 - (300 + 500)


def test_assigning_more_than_available_is_negative():
    plan = build_plan([mon("2026-01", 100, {"food": env(assigned=250)})])
    assert to_budget(plan, "2026-01") == -150  # 100 - 250


def test_last_months_remainder_carries_forward():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300)}),
        mon("2026-02", 500, {"food": env(assigned=200)}),
    ])
    assert to_budget(plan, "2026-02") == 1000  # (1000 - 300) + 500 - 200


def test_later_month_does_not_affect_earlier_month():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300)}),
        mon("2026-02", 500, {"food": env(assigned=900)}),
    ])
    assert to_budget(plan, "2026-01") == 700  # 1000 - 300


def test_overspending_without_carryover_is_deducted_next_month():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300, spent=450)}),
        mon("2026-02"),
    ])
    assert to_budget(plan, "2026-02") == 550  # (1000 - 300) - (450 - 300)


def test_overspending_is_not_deducted_in_its_own_month():
    plan = build_plan([mon("2026-01", 1000, {"food": env(assigned=300, spent=450)})])
    assert to_budget(plan, "2026-01") == 700  # 1000 - 300


def test_overspending_with_carryover_is_not_deducted():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300, spent=450, carryover=True)}),
        mon("2026-02", envelopes={"food": env(carryover=True)}),
    ])
    assert to_budget(plan, "2026-02") == 700  # 1000 - 300, no deduction


def test_one_envelopes_surplus_does_not_offset_anothers_overspending():
    plan = build_plan([
        mon("2026-01", 1000, {
            "food": env(assigned=300, spent=450),
            "rent": env(assigned=500, spent=100),
        }),
        mon("2026-02"),
    ])
    assert to_budget(plan, "2026-02") == 50  # (1000 - 800) - 150


def test_hold_is_subtracted_in_its_month():
    plan = build_plan([mon("2026-01", 1000, {"food": env(assigned=300)}, hold=200)])
    assert to_budget(plan, "2026-01") == 500  # 1000 - 300 - 200


def test_hold_comes_back_the_following_month():
    plan = build_plan([
        mon("2026-01", 1000, {"food": env(assigned=300)}, hold=200),
        mon("2026-02"),
    ])
    assert to_budget(plan, "2026-02") == 700  # (1000 - 300 - 200) + 200


def test_only_this_months_hold_counts():
    plan = build_plan([
        mon("2026-01", 1000, hold=200),
        mon("2026-02", 100, hold=50),
    ])
    assert to_budget(plan, "2026-02") == 1050  # (1000 - 200) + 200 + 100 - 50


def test_tracking_budget_returns_none():
    plan = build_plan(
        [mon("2026-01", 1000, {"food": env(assigned=300)})], tracking=True
    )
    assert to_budget(plan, "2026-01") is None  # tracking budgets have no To Budget


# NOT SETTLED: the layout of `plan` is undocumented; which keys and signs hold each month's income, assigned amounts, envelope spending or balances, carryover flags, holds and the tracking-budget marker?
