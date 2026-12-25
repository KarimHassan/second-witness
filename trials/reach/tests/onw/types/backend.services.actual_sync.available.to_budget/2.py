# ASSUMPTION, NOT FROM THE DOCUMENTATION: the layout of `plan` is not documented.
# The builders below assume a YNAB-style layout. All key names, the "YYYY-MM-01"
# month format and the tracking marker are guesses, confined to these builders.
# Until they are checked against the real layout, neither a pass nor a failure
# here is reliable evidence about the arithmetic. A wrong optional key could be
# silently ignored by the function.
import pytest

from backend.services.actual_sync.available import to_budget


def envelope(assigned=0, activity=0, balance=0, carryover=False, cid="food"):
    return {
        "id": cid,
        "name": cid,
        "budgeted": assigned,
        "activity": activity,
        "balance": balance,
        "carryover": carryover,
    }


def month(name, income=0, held=0, categories=()):
    categories = list(categories)
    return {
        "month": f"{name}-01",
        "income": income,
        "budgeted": sum(c["budgeted"] for c in categories),
        "activity": sum(c["activity"] for c in categories),
        "buffered": held,
        "categories": categories,
    }


def make_plan(*months, budget_type="envelope"):
    return {"budget_type": budget_type, "months": list(months)}


def test_income_less_assigned():
    plan = make_plan(
        month("2026-01", income=100_000, categories=[envelope(assigned=30_000, balance=30_000)])
    )
    # 0 left over + 100000 income - 30000 assigned = 70000
    assert to_budget(plan, "2026-01") == 70_000


def test_assigning_more_than_income_is_negative():
    plan = make_plan(
        month("2026-01", income=10_000, categories=[envelope(assigned=25_000, balance=25_000)])
    )
    # 10000 - 25000 = -15000
    assert to_budget(plan, "2026-01") == -15_000


def test_assigned_is_summed_over_envelopes():
    plan = make_plan(
        month(
            "2026-01",
            income=100_000,
            categories=[
                envelope(assigned=20_000, balance=20_000, cid="food"),
                envelope(assigned=35_000, balance=35_000, cid="rent"),
            ],
        )
    )
    # 100000 - (20000 + 35000) = 45000
    assert to_budget(plan, "2026-01") == 45_000


def test_leftover_rolls_into_next_month():
    plan = make_plan(
        month("2026-01", income=100_000, categories=[envelope(assigned=30_000, balance=30_000)]),
        month("2026-02", income=50_000, categories=[envelope(assigned=10_000, balance=40_000)]),
    )
    # January: 100000 - 30000 = 70000
    # February: 70000 + 50000 - 10000 = 110000
    assert to_budget(plan, "2026-02") == 110_000


def test_later_months_do_not_affect_earlier_month():
    plan = make_plan(
        month("2026-01", income=100_000),
        month("2026-02", income=50_000, held=5_000),
    )
    # January: 0 + 100000 = 100000
    assert to_budget(plan, "2026-01") == 100_000


def test_overspending_without_carryover_is_deducted_next_month():
    plan = make_plan(
        month(
            "2026-01",
            income=100_000,
            categories=[envelope(assigned=20_000, activity=-25_000, balance=-5_000)],
        ),
        month("2026-02", categories=[envelope()]),
    )
    # January: 100000 - 20000 = 80000
    # February: 80000 - 5000 overspent = 75000
    assert to_budget(plan, "2026-02") == 75_000


def test_overspending_is_not_deducted_in_its_own_month():
    plan = make_plan(
        month(
            "2026-01",
            income=100_000,
            categories=[envelope(assigned=20_000, activity=-25_000, balance=-5_000)],
        )
    )
    # 100000 - 20000 = 80000
    assert to_budget(plan, "2026-01") == 80_000


def test_overspending_with_carryover_is_not_deducted():
    plan = make_plan(
        month(
            "2026-01",
            income=100_000,
            categories=[
                envelope(assigned=20_000, activity=-25_000, balance=-5_000, carryover=True)
            ],
        ),
        month("2026-02", categories=[envelope(balance=-5_000, carryover=True)]),
    )
    # February: (100000 - 20000) - 0 = 80000
    assert to_budget(plan, "2026-02") == 80_000


def test_positive_envelope_balance_is_not_returned_to_budget():
    plan = make_plan(
        month("2026-01", income=100_000, categories=[envelope(assigned=20_000, balance=20_000)]),
        month("2026-02", categories=[envelope(balance=20_000)]),
    )
    # February: 100000 - 20000 = 80000
    assert to_budget(plan, "2026-02") == 80_000


def test_current_hold_is_deducted():
    plan = make_plan(month("2026-01", income=100_000, held=30_000))
    # 100000 - 30000 held = 70000
    assert to_budget(plan, "2026-01") == 70_000


def test_earlier_hold_comes_back():
    plan = make_plan(
        month("2026-01", income=100_000, held=30_000),
        month("2026-02"),
    )
    # January: 100000 - 30000 = 70000
    # February: 70000 + 30000 returned = 100000
    assert to_budget(plan, "2026-02") == 100_000


def test_only_this_months_hold_counts():
    plan = make_plan(
        month("2026-01", income=100_000, held=30_000),
        month("2026-02", income=50_000, held=10_000),
        month("2026-03"),
    )
    # February: 100000 + 50000 - 10000 = 140000
    assert to_budget(plan, "2026-02") == 140_000
    # March: 100000 + 50000 = 150000, both earlier holds returned
    assert to_budget(plan, "2026-03") == 150_000


def test_tracking_budget_returns_none():
    plan = make_plan(month("2026-01", income=100_000), budget_type="tracking")
    assert to_budget(plan, "2026-01") is None


# NOT SETTLED: the keys and layout of `plan` (months, income, assigned, envelope balance, carryover, hold, budget type) are not documented; what exact structure does the function accept?
# NOT SETTLED: the result for a month absent from the plan is not stated; should it be computed from earlier months, be None, or be an error?
