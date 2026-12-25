import numpy as np
import pytest

from cellsim.cell.engine import Population, SimResult


def make_result(alive_weight):
    """Build a SimResult from an alive_weight array laid out as (time, group).

    The final population holds one live cell per group, weighted to match the
    last row of alive_weight, so the two records agree with each other.
    """
    aw = np.array(alive_weight, dtype=float)
    n_t, n_g = aw.shape
    final = Population(
        Y=np.zeros((n_g, 1)),
        weight=aw[-1].copy(),
        alive=np.ones(n_g, dtype=bool),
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
        alive_weight=aw,
        groups=np.arange(n_g),
        group_C_out=np.zeros((n_t, n_g)),
        mean_p53=np.zeros((n_t, n_g)),
        phase_frac=np.zeros((n_t, 4)),
        deaths=np.zeros((n_t, n_g)),
        final=final,
    )


def test_ratio_of_final_weights_to_group_zero():
    result = make_result([[100.0, 100.0, 100.0],
                          [200.0, 100.0, 50.0]])
    # [200/200, 100/200, 50/200] = [1.0, 0.5, 0.25]
    np.testing.assert_allclose(result.viability(), [1.0, 0.5, 0.25])


def test_returns_one_value_per_group():
    result = make_result([[10.0, 10.0, 10.0, 10.0],
                          [20.0, 15.0, 10.0, 5.0],
                          [40.0, 30.0, 20.0, 10.0]])
    out = result.viability()
    assert out.shape == (4,)
    # [40/40, 30/40, 20/40, 10/40] = [1.0, 0.75, 0.5, 0.25]
    np.testing.assert_allclose(out, [1.0, 0.75, 0.5, 0.25])


def test_uses_only_the_final_time_point():
    early_a = make_result([[1.0, 9.0], [7.0, 3.0], [8.0, 2.0]])
    early_b = make_result([[500.0, 1.0], [2.0, 600.0], [8.0, 2.0]])
    # both end at [8, 2]: [8/8, 2/8] = [1.0, 0.25]
    np.testing.assert_allclose(early_a.viability(), [1.0, 0.25])
    np.testing.assert_allclose(early_b.viability(), [1.0, 0.25])


def test_relative_to_group_zero_own_final_not_initial_weight():
    result = make_result([[100.0, 100.0],
                          [400.0, 100.0]])
    # [400/400, 100/400] = [1.0, 0.25]
    np.testing.assert_allclose(result.viability(), [1.0, 0.25])


def test_group_above_control_exceeds_one():
    result = make_result([[10.0, 10.0, 10.0],
                          [20.0, 50.0, 30.0]])
    # [20/20, 50/20, 30/20] = [1.0, 2.5, 1.5]
    np.testing.assert_allclose(result.viability(), [1.0, 2.5, 1.5])


def test_extinct_treated_group_is_zero():
    result = make_result([[10.0, 10.0],
                          [30.0, 0.0]])
    # [30/30, 0/30] = [1.0, 0.0]
    np.testing.assert_allclose(result.viability(), [1.0, 0.0])


def test_single_group_is_one():
    result = make_result([[5.0], [17.0]])
    # [17/17] = [1.0]
    np.testing.assert_allclose(result.viability(), [1.0])


def test_non_integer_ratios():
    result = make_result([[1.0, 1.0, 1.0],
                          [0.3, 0.1, 0.2]])
    # [0.3/0.3, 0.1/0.3, 0.2/0.3] = [1, 1/3, 2/3]
    np.testing.assert_allclose(result.viability(), [1.0, 1.0 / 3.0, 2.0 / 3.0])


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_independent_of_weight_scale(scale):
    result = make_result(np.array([[4.0, 4.0], [8.0, 6.0]]) * scale)
    # [8s/8s, 6s/8s] = [1.0, 0.75]
    np.testing.assert_allclose(result.viability(), [1.0, 0.75])


def test_does_not_modify_alive_weight():
    result = make_result([[10.0, 10.0],
                          [40.0, 20.0]])
    result.viability()
    # input rows stay as given
    np.testing.assert_array_equal(result.alive_weight, [[10.0, 10.0], [40.0, 20.0]])


# NOT SETTLED: the layout of alive_weight is not stated (these tests assume shape (time, group)); what are its axes?
# NOT SETTLED: "group 0" could mean the first column or the group labelled 0 in `groups`; which is the reference when the two differ?
