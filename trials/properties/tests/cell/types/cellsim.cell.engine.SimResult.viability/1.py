import numpy as np
import pytest

from cellsim.cell.engine import Population, SimResult


def make_result(history):
    """Build a SimResult from alive weights laid out as (time, group).

    There is one cell per group, and the final Population agrees with the last
    row of alive_weight.
    """
    history = np.asarray(history, dtype=float)
    n_t, n_g = history.shape
    last = history[-1].copy()

    final = Population(
        Y=np.zeros((n_g, 1)),
        weight=last.copy(),
        alive=last > 0,
        in_M=np.zeros(n_g, dtype=bool),
        t_in_M=np.zeros(n_g),
        arrest_h=np.zeros(n_g),
        generation=np.zeros(n_g, dtype=int),
        C_out=np.zeros(n_g),
        forced_D=np.zeros(n_g, dtype=bool),
        het_bcl2=np.ones(n_g),
        het_uptake=np.ones(n_g),
        t_h=float(n_t - 1),
    )

    return SimResult(
        t_h=np.arange(n_t, dtype=float),
        alive_weight=history,
        groups=np.arange(n_g),
        group_C_out=np.arange(n_g, dtype=float),
        mean_p53=np.zeros((n_t, n_g)),
        phase_frac=np.zeros((n_t, n_g, 4)),
        deaths=np.zeros((n_t, n_g)),
        final=final,
    )


def test_ratio_of_each_group_to_group_zero():
    res = make_result([[100, 100, 100],
                       [200, 100, 50]])
    # 200/200 = 1, 100/200 = 0.5, 50/200 = 0.25
    np.testing.assert_allclose(res.viability(), [1.0, 0.5, 0.25])


def test_returns_one_value_per_group():
    res = make_result([[10, 10, 10, 10],
                       [20, 15, 10, 5],
                       [40, 30, 20, 10]])
    out = res.viability()
    assert isinstance(out, np.ndarray)
    # 4 groups, so shape (4,)
    assert out.shape == (4,)
    # 40/40 = 1, 30/40 = 0.75, 20/40 = 0.5, 10/40 = 0.25
    np.testing.assert_allclose(out, [1.0, 0.75, 0.5, 0.25])


def test_uses_final_time_not_initial_or_peak():
    res = make_result([[100, 100],
                       [900, 300],
                       [80, 20]])
    # final row: 80/80 = 1, 20/80 = 0.25
    np.testing.assert_allclose(res.viability(), [1.0, 0.25])


def test_group_larger_than_reference_exceeds_one():
    res = make_result([[10, 10, 10],
                       [20, 50, 30]])
    # 20/20 = 1, 50/20 = 2.5, 30/20 = 1.5 (not clipped, not scaled to the maximum)
    np.testing.assert_allclose(res.viability(), [1.0, 2.5, 1.5])


def test_extinct_group_has_zero_viability():
    res = make_result([[100, 100, 100],
                       [400, 0, 100]])
    # 400/400 = 1, 0/400 = 0, 100/400 = 0.25
    np.testing.assert_allclose(res.viability(), [1.0, 0.0, 0.25])


def test_reference_is_relative_to_its_own_final_weight_not_its_initial():
    res = make_result([[100, 100],
                       [300, 150]])
    # group 0: 300/300 = 1 (not 300/100 = 3); group 1: 150/300 = 0.5
    np.testing.assert_allclose(res.viability(), [1.0, 0.5])


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_independent_of_weight_units(scale):
    res = make_result(np.array([[8.0, 8.0, 8.0],
                                [16.0, 12.0, 4.0]]) * scale)
    # the scale cancels: 16/16 = 1, 12/16 = 0.75, 4/16 = 0.25
    np.testing.assert_allclose(res.viability(), [1.0, 0.75, 0.25])


def test_single_group_is_one():
    res = make_result([[5],
                       [7]])
    # 7/7 = 1
    np.testing.assert_allclose(res.viability(), [1.0])


def test_does_not_modify_alive_weight():
    res = make_result([[100, 100],
                       [200, 50]])
    before = res.alive_weight.copy()
    res.viability()
    np.testing.assert_array_equal(res.alive_weight, before)


# NOT SETTLED: the layout of alive_weight is not stated (these tests assume shape (time, group)); which axis is time and which is group?
