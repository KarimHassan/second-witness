import numpy as np
import pytest

from akkudoktoreos.optimization.kernel.problem import PlanningProblem
from akkudoktoreos.optimization.search.actions import slot_scale


def make_problem(slots, first_slot_fraction=None, slot_duration_h=1.0, **extra):
    kwargs = dict(
        slot_duration_h=slot_duration_h,
        pv_wh=np.linspace(0.0, 500.0, slots),
        load_wh=np.linspace(300.0, 700.0, slots),
        import_price_per_wh=np.full(slots, 0.0003),
        feed_in_tariff_per_wh=np.full(slots, 0.00008),
    )
    if first_slot_fraction is not None:
        kwargs["first_slot_fraction"] = first_slot_fraction
    kwargs.update(extra)
    return PlanningProblem(**kwargs)


def test_returns_numpy_array_with_one_value_per_slot():
    result = slot_scale(make_problem(24, 0.5))
    assert isinstance(result, np.ndarray)
    assert result.shape == (24,)  # one value for each of the 24 slots


def test_default_fraction_simulates_every_slot_completely():
    result = slot_scale(make_problem(6))
    # default first_slot_fraction = 1.0, so all 6 slots are whole
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("fraction", [0.01, 0.25, 0.5, 0.75, 0.999, 1.0])
def test_only_slot_zero_is_scaled_by_fraction(fraction):
    result = slot_scale(make_problem(5, fraction))
    # slot 0 = the part still ahead; slots 1..4 = 1
    np.testing.assert_allclose(result, [fraction, 1.0, 1.0, 1.0, 1.0])


@pytest.mark.parametrize("slot_duration_h", [0.25, 0.5, 1.0, 2.0])
def test_result_is_a_fraction_independent_of_slot_duration(slot_duration_h):
    result = slot_scale(make_problem(4, 0.4, slot_duration_h=slot_duration_h))
    # a part of a slot, not hours: slot 0 = 0.4 for every duration
    np.testing.assert_allclose(result, [0.4, 1.0, 1.0, 1.0])


def test_single_slot_horizon():
    result = slot_scale(make_problem(1, 0.3))
    assert result.shape == (1,)
    np.testing.assert_allclose(result, [0.3])  # the only slot is slot 0


def test_long_quarter_hour_horizon():
    result = slot_scale(make_problem(192, 2.0 / 3.0, slot_duration_h=0.25))
    expected = np.ones(192)  # 48 h / 0.25 h = 192 slots
    expected[0] = 2.0 / 3.0  # 10 of 15 minutes still ahead
    assert result.shape == (192,)
    np.testing.assert_allclose(result, expected)


def test_tail_series_do_not_add_slots():
    problem = make_problem(
        3,
        0.5,
        tail_pv_wh=np.full(7, 100.0),
        tail_load_wh=np.full(7, 200.0),
        tail_import_price_per_wh=np.full(7, 0.0003),
        tail_feed_in_tariff_per_wh=np.full(7, 0.00008),
    )
    result = slot_scale(problem)
    # 3 simulated slots; the 7 tail values are not slots of the horizon
    np.testing.assert_allclose(result, [0.5, 1.0, 1.0])


def test_does_not_modify_the_forecasts():
    problem = make_problem(4, 0.5)
    pv_before = problem.pv_wh.copy()
    load_before = problem.load_wh.copy()
    slot_scale(problem)
    # forecasts of slot 0 are already reduced and must stay as given
    np.testing.assert_array_equal(problem.pv_wh, pv_before)
    np.testing.assert_array_equal(problem.load_wh, load_before)
