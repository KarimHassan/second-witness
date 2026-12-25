import inspect

import numpy as np
import pytest

from backend.services.actual_sync.available import to_budget

# The documentation does not say how `plan` is laid out (key names, nesting,
# signs, how carryover, holds or a tracking budget are marked). Rather than guess,
# every value test builds its input through make_plan(). Fill it in from the
# real plan format. Until then those tests SKIP and are no evidence of correctness.


def make_plan(months, tracking=False):
    """Turn the neutral description below into the real `plan` dict.

    months: list, oldest first, of
        {"month": "YYYY-MM", "income": int, "held": int,
         "categories": [{"id": str, "assigned": int, "activity": int,
                         "balance": int, "carryover": bool}]}
    activity is negative for spending; balance is the envelope's balance at
    month end. tracking=True means a tracking budget.
    """
    pytest.skip("plan format is not documented: implement make_plan()")


def cat(cid, assigned=0, activity=0, balance=None, carryover=False):
    if balance is None:
        balance = assigned + activity
    return {"id": cid, "assigned": assigned, "activity": activity,
            "balance": balance, "carryover": carryover}


def month(name, income=0, held=0, categories=()):
    return {"month": name, "income": income, "held": held,
            "categories": list(categories)}


def check(months, target, expected):
    result = to_budget(make_plan(months), target)
    assert isinstance(result, (int, np.integer))
    assert result == expected


def test_signature_takes_plan_and_month():
    assert list(inspect.signature(to_budget).parameters) == ["plan", "month"]


def test_income_less_assigned():
    months = [month("2026-01", income=1000,
                    categories=[cat("a", assigned=300), cat("b", assigned=200)])]
    check(months, "2026-01", 500)  # 1000 - (300 + 200) = 500


def test_over_assigning_is_negative():
    months = [month("2026-01", income=100, categories=[cat("a", assigned=250)])]
    check(months, "2026-01", -150)  # 100 - 250 = -150


def test_left_to_budget_rolls_into_next_month():
    months = [
        month("2026-01", income=1000, categories=[cat("a", assigned=400)]),
        month("2026-02", income=200,
              categories=[cat("a", assigned=100, balance=500)]),
    ]
    check(months, "2026-01", 600)  # 1000 - 400 = 600
    check(months, "2026-02", 700)  # 600 + 200 - 100 = 700


def test_spending_within_envelope_does_not_change_to_budget():
    months = [month("2026-01", income=1000,
                    categories=[cat("a", assigned=400, activity=-150)])]
    check(months, "2026-01", 600)  # 1000 - 400 = 600


def test_overspending_without_carryover_is_taken_next_month():
    months = [
        month("2026-01", income=1000,
              categories=[cat("a", assigned=100, activity=-160)]),  # balance -60
        month("2026-02"),
    ]
    check(months, "2026-01", 900)  # 1000 - 100 = 900
    check(months, "2026-02", 840)  # 900 - 60 = 840


def test_overspending_with_carryover_is_not_taken():
    months = [
        month("2026-01", income=1000,
              categories=[cat("a", assigned=100, activity=-160, carryover=True)]),
        month("2026-02",
              categories=[cat("a", balance=-60, carryover=True)]),
    ]
    check(months, "2026-02", 900)  # (1000 - 100) - 0 = 900


def test_only_flagless_overspent_envelopes_are_summed():
    months = [
        month("2026-01", income=1000, categories=[
            cat("a", assigned=100, activity=-130),                  # -30
            cat("b", assigned=50, activity=-70),                    # -20
            cat("c", assigned=10, activity=-50, carryover=True),    # -40, kept
            cat("d", assigned=200, activity=-20),                   # +180
        ]),
        month("2026-02"),
    ]
    # January: 1000 - (100 + 50 + 10 + 200) = 640
    check(months, "2026-02", 590)  # 640 - (30 + 20) = 590


def test_hold_in_this_month_is_subtracted():
    months = [month("2026-01", income=1000, held=250,
                    categories=[cat("a", assigned=300)])]
    check(months, "2026-01", 450)  # 1000 - 300 - 250 = 450


def test_earlier_hold_has_come_back():
    months = [
        month("2026-01", income=1000, held=250,
              categories=[cat("a", assigned=300)]),
        month("2026-02"),
        month("2026-03"),
    ]
    # January: 1000 - 300 - 250 = 450; February: 450 + 250 returned = 700
    check(months, "2026-02", 700)
    check(months, "2026-03", 700)  # returned once only: 700 + 0 = 700


def test_only_this_months_hold_counts():
    months = [
        month("2026-01", income=1000, held=250),
        month("2026-02", income=100, held=400),
    ]
    # January: 1000 - 250 = 750; February: 750 + 250 + 100 - 400 = 700
    check(months, "2026-02", 700)


def test_later_months_do_not_affect_earlier_month():
    months = [
        month("2026-01", income=500, categories=[cat("a", assigned=200)]),
        month("2026-02", income=9000, held=100,
              categories=[cat("a", assigned=50, balance=250)]),
    ]
    check(months, "2026-01", 300)  # 500 - 200 = 300


def test_tracking_budget_has_no_to_budget():
    months = [month("2026-01", income=1000, categories=[cat("a", assigned=300)])]
    assert to_budget(make_plan(months, tracking=True), "2026-01") is None


# NOT SETTLED: the layout of `plan` (keys for months, income, assigned, balances, carryover, hold and budget type, and their signs) is not given; what is the exact input schema?
