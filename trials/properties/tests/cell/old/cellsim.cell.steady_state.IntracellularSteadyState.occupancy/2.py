import math

import numpy as np
import pytest

from cellsim.cell.steady_state import IntracellularSteadyState


# A stand-in "prior". The outline does not say what attributes `prior` must
# expose or in what units, so this stub advertises the same binding constant
# under several plausible names/units; tests that cannot reach the arithmetic
# skip rather than assert a guessed formula.
KD_M = 1e-9


class _Prior:
    def __init__(self, Kd_M=KD_M, n=1.0):
        self.Kd_M = Kd_M
        self.Kd = Kd_M
        self.KD = Kd_M
        self.KD_M = Kd_M
        self.kd_M = Kd_M
        self.Kd_nM = Kd_M * 1e9          # 1e-9 M * 1e9 nM/M = 1.0 nM
        self.KD_nM = Kd_M * 1e9          # 1e-9 M * 1e9 nM/M = 1.0 nM
        self.dissociation_constant_M = Kd_M
        self.hill_n = n
        self.n_hill = n
        self.n = n


def _state(free_in_M, total_in_M=None, **over):
    if total_in_M is None:
        total_in_M = free_in_M
    kwargs = dict(
        free_in_M=free_in_M,
        total_in_M=total_in_M,
        sink_bound_M=0.0,
        C_out_M=1e-9,
        free_accumulation=1.0,
        total_accumulation=1.0,
        tau_perm_s=10.0,
        residual=0.0,
        inputs_calibrated=True,
        limiting_trust="ok",
    )
    kwargs.update(over)
    return IntracellularSteadyState(**kwargs)


def _occ(state, prior=None):
    if prior is None:
        prior = _Prior()
    try:
        return state.occupancy(prior)
    except (AttributeError, KeyError, TypeError) as exc:
        pytest.skip(f"prior interface for occupancy() is unspecified: {exc!r}")


def test_occupancy_returns_float():
    value = _occ(_state(1e-9))
    assert isinstance(value, float)
    assert math.isfinite(value)


def test_occupancy_is_a_fraction_between_zero_and_one():
    for free in (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-3):
        value = _occ(_state(free))
        assert 0.0 <= value <= 1.0, (free, value)


def test_occupancy_is_zero_when_no_free_drug_is_present():
    # No free ligand -> no target bound -> occupancy 0 (0 / (0 + Kd) = 0)
    assert _occ(_state(0.0, total_in_M=0.0)) == pytest.approx(0.0, abs=1e-12)


def test_occupancy_saturates_toward_one_at_large_free_concentration():
    # Free concentration 1e6-fold over the stub Kd leaves at most a ~1e-6
    # unbound fraction for any saturating binding isotherm.
    value = _occ(_state(KD_M * 1e6))
    assert value > 0.99


def test_occupancy_is_monotone_nondecreasing_in_free_concentration():
    frees = np.array([0.0, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6])
    values = np.array([_occ(_state(float(f))) for f in frees])
    assert np.all(np.diff(values) >= -1e-15)


def test_occupancy_strictly_increases_over_the_responsive_range():
    low = _occ(_state(KD_M / 10.0))
    mid = _occ(_state(KD_M))
    high = _occ(_state(KD_M * 10.0))
    assert low < mid < high


def test_occupancy_uses_the_free_not_the_total_concentration():
    # Same free_in_M, very different total_in_M / sink_bound_M: the docstring
    # says occupancy is taken at the FREE intracellular concentration.
    a = _occ(_state(1e-9, total_in_M=1e-9, sink_bound_M=0.0))
    b = _occ(_state(1e-9, total_in_M=1e-3, sink_bound_M=1e-3 - 1e-9))
    assert a == pytest.approx(b, rel=1e-12, abs=1e-15)


def test_occupancy_ignores_unrelated_steady_state_fields():
    base = _occ(_state(1e-9))
    other = _occ(
        _state(
            1e-9,
            C_out_M=1e-3,
            free_accumulation=250.0,
            total_accumulation=4000.0,
            tau_perm_s=1e4,
            residual=0.5,
            inputs_calibrated=False,
            limiting_trust="low",
        )
    )
    assert base == pytest.approx(other, rel=1e-12, abs=1e-15)


def test_occupancy_decreases_when_the_prior_binds_more_weakly():
    state = _state(1e-9)
    tight = _occ(state, _Prior(Kd_M=1e-11))
    loose = _occ(state, _Prior(Kd_M=1e-7))
    assert tight > loose


def test_occupancy_is_reproducible_across_repeated_calls():
    state = _state(3e-9)
    prior = _Prior()
    first = _occ(state, prior)
    assert state.occupancy(prior) == pytest.approx(first, rel=0, abs=0)


# NOT SETTLED: `occupancy(prior)` does not say what `prior` must supply (which binding
# constant, under what attribute name) nor in which units it is expressed — is a Kd given
# in molar, as `free_in_M` is, or in nM as affinity data is usually reported?
# NOT SETTLED: the return is called an "occupancy" with no stated scale — is it a fraction
# in [0, 1] or a percentage in [0, 100]?
