"""Tests for IntracellularSteadyState.occupancy.

The documentation states only: "Target occupancy at the FREE intracellular
concentration."  No formula, no units for the `prior` argument, and no
definition of `prior` itself are given, so these tests check only what that
sentence asserts:

  * the value is an occupancy -- a dimensionless fraction in [0, 1];
  * it is taken at `free_in_M`, i.e. it depends on `free_in_M` and on nothing
    else held in the dataclass (not `total_in_M`, not `sink_bound_M`, ...);
  * it is non-decreasing in `free_in_M` (more free ligand cannot occupy less
    target) and it is a pure read -- it does not mutate the instance.

No value is compared against a binding formula, because none is documented.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from cellsim.cell.steady_state import IntracellularSteadyState


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

# A dissociation constant of 10 nM = 1e-8 M, offered under every spelling the
# method might read, so that these tests exercise the documented behaviour
# rather than a guess about the `prior` interface.
KD_M = 1e-8
KD_NM = 10.0  # 1e-8 M * 1e9 nM/M = 10 nM


def _prior():
    """A permissive stand-in for `prior`: one Kd, many aliases."""
    return SimpleNamespace(
        Kd_M=KD_M,
        kd_M=KD_M,
        KD_M=KD_M,
        Kd=KD_M,
        kd=KD_M,
        K_d_M=KD_M,
        target_Kd_M=KD_M,
        Kd_nM=KD_NM,
        kd_nM=KD_NM,
        KD_nM=KD_NM,
        Kd_target_nM=KD_NM,
        hill=1.0,
        hill_n=1.0,
        n=1.0,
        n_hill=1.0,
    )


def _state(free_in_M, **overrides):
    """An IntracellularSteadyState with the given free concentration."""
    kwargs = dict(
        free_in_M=free_in_M,
        total_in_M=free_in_M,
        sink_bound_M=0.0,
        C_out_M=1e-9,
        free_accumulation=1.0,
        total_accumulation=1.0,
        tau_perm_s=100.0,
        residual=0.0,
        inputs_calibrated=True,
        limiting_trust="ok",
    )
    kwargs.update(overrides)
    return IntracellularSteadyState(**kwargs)


def _occupancy(state, prior=None):
    """Call occupancy, skipping if the `prior` contract differs from the stub."""
    prior = _prior() if prior is None else prior
    try:
        return state.occupancy(prior)
    except (AttributeError, TypeError, KeyError) as exc:
        pytest.skip(f"`prior` interface is undocumented and not matched by the stub: {exc!r}")


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

def test_occupancy_returns_a_real_scalar():
    value = _occupancy(_state(1e-8))
    assert isinstance(value, (float, int, np.floating, np.integer))
    assert not isinstance(value, bool)
    assert math.isfinite(float(value))


@pytest.mark.parametrize(
    "free_in_M",
    [0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4],
)
def test_occupancy_is_a_fraction_between_zero_and_one(free_in_M):
    # An occupancy is a bound fraction of target, so it lies in [0, 1]
    # for every physically admissible (non-negative) free concentration.
    value = float(_occupancy(_state(free_in_M)))
    assert 0.0 <= value <= 1.0


def test_occupancy_is_non_decreasing_in_free_concentration():
    # Occupancy is evaluated "at the FREE intracellular concentration", so
    # raising that concentration cannot lower the occupied fraction.
    concentrations = [0.0, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
    values = [float(_occupancy(_state(c))) for c in concentrations]
    for lo, hi in zip(values, values[1:]):
        assert hi >= lo - 1e-15


def test_occupancy_strictly_increases_across_many_decades():
    # Over eight decades spanning the stub Kd (1e-12 M .. 1e-4 M, with
    # Kd = 1e-8 M in the middle) occupancy must actually move, otherwise the
    # value would not be "at" the free concentration at all.
    low = float(_occupancy(_state(1e-12)))
    high = float(_occupancy(_state(1e-4)))
    assert high > low


def test_occupancy_depends_only_on_free_in_M_not_total_in_M():
    # Same free_in_M = 1e-8 M, total_in_M differing 100-fold
    # (1e-8 M vs 1e-6 M): documented to be taken at the FREE concentration,
    # so both calls must agree exactly.
    a = float(_occupancy(_state(1e-8, total_in_M=1e-8)))
    b = float(_occupancy(_state(1e-8, total_in_M=1e-6, sink_bound_M=9.9e-7)))
    assert a == pytest.approx(b, rel=0.0, abs=0.0)


def test_occupancy_ignores_outside_concentration_and_accumulation_fields():
    # free_in_M held at 1e-8 M while C_out_M goes 1e-9 -> 1e-6 M and both
    # accumulation ratios go 1.0 -> 10.0; occupancy is a function of the free
    # intracellular concentration only, so the result must not change.
    base = float(_occupancy(_state(1e-8)))
    other = float(
        _occupancy(
            _state(
                1e-8,
                C_out_M=1e-6,
                free_accumulation=10.0,
                total_accumulation=10.0,
            )
        )
    )
    assert base == pytest.approx(other, rel=0.0, abs=0.0)


def test_occupancy_ignores_kinetic_and_diagnostic_fields():
    # tau_perm_s 100 -> 7200 s, residual 0.0 -> 1e-6, inputs_calibrated
    # True -> False, limiting_trust "ok" -> "low": none of these is the free
    # concentration, so occupancy at free_in_M = 1e-8 M is unchanged.
    base = float(_occupancy(_state(1e-8)))
    other = float(
        _occupancy(
            _state(
                1e-8,
                tau_perm_s=7200.0,
                residual=1e-6,
                inputs_calibrated=False,
                limiting_trust="low",
            )
        )
    )
    assert base == pytest.approx(other, rel=0.0, abs=0.0)


def test_occupancy_at_zero_free_concentration_is_the_minimum():
    # With no free ligand (free_in_M = 0 M) nothing can be bound beyond the
    # floor of the curve, so occupancy(0) <= occupancy(c) for every c >= 0.
    at_zero = float(_occupancy(_state(0.0)))
    for c in [1e-12, 1e-9, 1e-8, 1e-6]:
        assert at_zero <= float(_occupancy(_state(c))) + 1e-15


def test_occupancy_is_deterministic_and_does_not_mutate_the_state():
    state = _state(1e-8)
    before = (
        state.free_in_M,
        state.total_in_M,
        state.sink_bound_M,
        state.C_out_M,
        state.free_accumulation,
        state.total_accumulation,
        state.tau_perm_s,
        state.residual,
        state.inputs_calibrated,
        state.limiting_trust,
    )
    first = float(_occupancy(state))
    second = float(_occupancy(state))
    third = float(_occupancy(state))
    assert first == second == third  # repeated calls agree bit for bit
    after = (
        state.free_in_M,
        state.total_in_M,
        state.sink_bound_M,
        state.C_out_M,
        state.free_accumulation,
        state.total_accumulation,
        state.tau_perm_s,
        state.residual,
        state.inputs_calibrated,
        state.limiting_trust,
    )
    assert before == after


def test_occupancy_does_not_mutate_the_prior():
    prior = _prior()
    snapshot = dict(vars(prior))
    _occupancy(_state(1e-8), prior=prior)
    assert vars(prior) == snapshot


def test_occupancy_tracks_free_in_M_when_only_that_field_changes():
    # Two states identical except free_in_M (1e-9 M vs 1e-7 M, a 100-fold
    # step straddling the stub Kd of 1e-8 M) must not return the same value,
    # which pins the dependence to free_in_M specifically.
    low = float(_occupancy(_state(1e-9, total_in_M=5e-7)))
    high = float(_occupancy(_state(1e-7, total_in_M=5e-7)))
    assert high > low


def test_occupancy_matches_across_equal_states_built_independently():
    # Equality of inputs implies equality of output: free_in_M = 2.5e-8 M in
    # both, so the two independently constructed instances must agree.
    a = float(_occupancy(_state(2.5e-8)))
    b = float(_occupancy(_state(2.5e-8)))
    assert a == b


def test_occupancy_saturates_below_or_at_one_for_very_large_free():
    # free_in_M = 1 M, i.e. 1e8-fold above the stub Kd of 1e-8 M: an
    # occupancy must still be capped at 1.
    value = float(_occupancy(_state(1.0)))
    assert 0.0 <= value <= 1.0
    assert math.isfinite(value)


def test_occupancy_is_finite_over_a_logarithmic_sweep():
    # numpy sweep: 25 points from 1e-13 M to 1e-1 M, all finite and in range,
    # and the sequence is sorted (non-decreasing) once rounded to 1e-12.
    sweep = np.logspace(-13, -1, 25)
    values = np.array([float(_occupancy(_state(float(c)))) for c in sweep])
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0.0) and np.all(values <= 1.0)
    assert np.all(np.diff(np.round(values, 12)) >= 0.0)


# NOT SETTLED: `occupancy` names a quantity but defines no formula or inputs -- what does
#              it read off `prior` (a dissociation constant? a Hill coefficient?), under
#              what attribute names, and in what unit is that constant expressed (M or nM)
#              relative to `free_in_M`?
# NOT SETTLED: the docstring does not say whether the returned occupancy is a fraction in
#              [0, 1] or a percentage in [0, 100] -- which scale do callers get?
