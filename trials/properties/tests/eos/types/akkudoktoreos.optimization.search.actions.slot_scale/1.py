import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.search.actions import slot_scale


def make_problem(slots, **kwargs):
    data = {
        "slot_duration_h": 1.0,
        "pv_wh": np.full(slots, 100.0),
        "load_wh": np.full(slots, 200.0),
        "import_price_per_wh": np.full(slots, 0.0003),
        "feed_in_tariff_per_wh": np.full(slots, 0.00008),
    }
    data.update(kwargs)
    return PlanningProblem(**data)


def test_full_first_slot_by_default():
    result = slot_scale(make_problem(4))
    # default first_slot_fraction = 1.0, so all 4 slots are fully simulated
    expected = np.array([1.0, 1.0, 1.0, 1.0])
    assert isinstance(result, np.ndarray)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("fraction", [1e-6, 0.25, 0.5, 0.75, 0.999, 1.0])
def test_only_first_slot_is_scaled(fraction):
    result = slot_scale(make_problem(5, first_slot_fraction=fraction))
    # slot 0 = fraction; slots 1..4 = 1
    expected = np.array([fraction, 1.0, 1.0, 1.0, 1.0])
    assert result.shape == (5,)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0.0)


def test_single_slot_horizon():
    result = slot_scale(make_problem(1, first_slot_fraction=0.4))
    # the only slot is slot 0, so it is 0.4
    assert result.shape == (1,)
    np.testing.assert_allclose(result, np.array([0.4]))


@pytest.mark.parametrize("duration_h", [0.25, 0.5, 1.0, 2.0])
def test_result_is_a_fraction_not_hours(duration_h):
    problem = make_problem(3, slot_duration_h=duration_h, first_slot_fraction=0.6)
    # part of each slot, independent of the slot duration: [0.6, 1, 1]
    np.testing.assert_allclose(slot_scale(problem), np.array([0.6, 1.0, 1.0]))


def test_independent_of_series_values():
    problem = make_problem(
        3,
        pv_wh=np.array([0.0, 500.0, 1200.0]),
        load_wh=np.array([900.0, 0.0, 50.0]),
        first_slot_fraction=0.3,
    )
    # only first_slot_fraction matters: [0.3, 1, 1]
    np.testing.assert_allclose(slot_scale(problem), np.array([0.3, 1.0, 1.0]))


def test_integer_series_do_not_truncate_fraction():
    problem = make_problem(
        3,
        pv_wh=np.array([1, 2, 3]),
        load_wh=np.array([4, 5, 6]),
        first_slot_fraction=0.25,
    )
    # slot 0 = 0.25 (must not be truncated to 0)
    np.testing.assert_allclose(slot_scale(problem), np.array([0.25, 1.0, 1.0]))


def test_tail_series_do_not_add_slots():
    problem = make_problem(
        3,
        first_slot_fraction=0.5,
        tail_pv_wh=np.full(2, 10.0),
        tail_load_wh=np.full(2, 20.0),
        tail_import_price_per_wh=np.full(2, 0.0003),
        tail_feed_in_tariff_per_wh=np.full(2, 0.00008),
    )
    # 3 planned slots; the 2 tail slots are not part of the per-slot series: [0.5, 1, 1]
    result = slot_scale(problem)
    assert result.shape == (3,)
    np.testing.assert_allclose(result, np.array([0.5, 1.0, 1.0]))


def test_long_quarter_hour_horizon():
    problem = make_problem(192, slot_duration_h=0.25, first_slot_fraction=0.2)
    result = slot_scale(problem)
    # 192 slots: slot 0 = 0.2, the other 191 = 1; sum = 0.2 + 191 = 191.2
    assert result.shape == (192,)
    assert result[0] == pytest.approx(0.2)
    np.testing.assert_allclose(result[1:], np.ones(191))
    assert result.sum() == pytest.approx(191.2)


def test_problem_is_not_modified_and_calls_are_repeatable():
    problem = make_problem(3, first_slot_fraction=0.5)
    first = slot_scale(problem)
    second = slot_scale(problem)
    # both calls give [0.5, 1, 1]; the slot 0 forecasts stay 100 Wh and 200 Wh
    np.testing.assert_allclose(first, np.array([0.5, 1.0, 1.0]))
    np.testing.assert_allclose(second, np.array([0.5, 1.0, 1.0]))
    np.testing.assert_allclose(problem.pv_wh, np.full(3, 100.0))
    np.testing.assert_allclose(problem.load_wh, np.full(3, 200.0))
    assert problem.first_slot_fraction == 0.5
