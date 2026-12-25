import math

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic

# The docstring states only that the return value is the steady-state ratio
# total_in / total_out for a polyprotic drug.  It gives no expression for that
# ratio, so the tests below check only what that statement itself fixes:
# the value is a ratio of the same quantity measured in two compartments, so it
# is a positive finite number, it is 1 when the two compartments are identical,
# and it inverts when the two compartments are exchanged.  No numeric value is
# asserted against a partitioning formula, because none is documented.
# "acid" and "base" are used as ion_type values only because the parameter is
# called ion_type; see NOT SETTLED below.

ION_TYPES = ["acid", "base"]

PKA_SETS = [
    [4.0],
    [7.4],
    [3.5, 8.2],
    [2.0, 6.0, 10.0],
]


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_returns_real_finite_number(pKas, ion_type):
    r = accumulation_ratio_polyprotic(pKas, 5.0, 7.4, ion_type)
    assert isinstance(r, (float, int, np.floating, np.integer))
    assert math.isfinite(float(r))


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_ratio_is_strictly_positive(pKas, ion_type):
    # total_in and total_out are concentrations of the same drug, so their
    # ratio cannot be zero or negative.
    for pH_in, pH_out in [(4.0, 7.4), (7.4, 4.0), (6.0, 6.5), (8.0, 5.0)]:
        assert float(accumulation_ratio_polyprotic(pKas, pH_in, pH_out, ion_type)) > 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
@pytest.mark.parametrize("pH", [3.0, 5.0, 7.4, 9.0])
def test_identical_compartments_give_unity(pKas, ion_type, pH):
    # Same pH inside and outside => total_in == total_out => total_in/total_out
    # = 1.0, whatever the pKas are.
    r = accumulation_ratio_polyprotic(pKas, pH, pH, ion_type)
    assert float(r) == pytest.approx(1.0, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
@pytest.mark.parametrize("pH_in,pH_out", [(5.0, 7.4), (7.4, 5.0), (2.5, 9.5), (6.8, 7.2)])
def test_exchanging_compartments_inverts_the_ratio(pKas, ion_type, pH_in, pH_out):
    # Swapping the two compartments swaps numerator and denominator of
    # total_in/total_out, so the two results multiply to 1:
    # (A/B) * (B/A) = 1
    forward = float(accumulation_ratio_polyprotic(pKas, pH_in, pH_out, ion_type))
    backward = float(accumulation_ratio_polyprotic(pKas, pH_out, pH_in, ion_type))
    assert forward * backward == pytest.approx(1.0, rel=1e-9)
    assert backward == pytest.approx(1.0 / forward, rel=1e-9)


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_depends_on_the_inside_ph(pKas, ion_type):
    # The ratio is a property of the two compartments, so changing the inside
    # pH by several units away from every pKa in the set must change it.
    low = float(accumulation_ratio_polyprotic(pKas, 2.0, 7.4, ion_type))
    high = float(accumulation_ratio_polyprotic(pKas, 12.0, 7.4, ion_type))
    assert low != pytest.approx(high, rel=1e-6)


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_monotonic_in_inside_ph(pKas, ion_type):
    # total_in/total_out as a function of pH_in is monotone for a fixed
    # outside pH: the trend must not reverse direction partway.
    pH_values = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
    values = [
        float(accumulation_ratio_polyprotic(pKas, pH, 7.4, ion_type)) for pH in pH_values
    ]
    diffs = [b - a for a, b in zip(values, values[1:])]
    non_decreasing = all(d >= -1e-12 for d in diffs)
    non_increasing = all(d <= 1e-12 for d in diffs)
    assert non_decreasing or non_increasing


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_unity_crossing_only_where_phs_are_equal(pKas, ion_type):
    # Since the ratio is 1 exactly when the compartments match, a different
    # inside pH must not also give exactly 1 (the drug is ionisable, so its
    # total concentration is pH dependent).
    for pH_in in [2.0, 4.0, 6.0, 9.0, 11.0]:
        r = float(accumulation_ratio_polyprotic(pKas, pH_in, 7.4, ion_type))
        assert abs(r - 1.0) > 1e-9


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", PKA_SETS)
def test_acid_and_base_respond_in_opposite_directions(pKas, ion_type):
    # An acid and a base cannot both concentrate in the more acidic
    # compartment: for the same pKas and the same pH pair, the two ion types
    # must put the ratio on opposite sides of 1.
    acid = float(accumulation_ratio_polyprotic(pKas, 5.0, 7.4, "acid"))
    base = float(accumulation_ratio_polyprotic(pKas, 5.0, 7.4, "base"))
    assert (acid - 1.0) * (base - 1.0) < 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_sequence_types_agree(ion_type):
    # pKas is a container of numbers; list, tuple and ndarray describing the
    # same set must give the same ratio.
    as_list = float(accumulation_ratio_polyprotic([3.5, 8.2], 5.0, 7.4, ion_type))
    as_tuple = float(accumulation_ratio_polyprotic((3.5, 8.2), 5.0, 7.4, ion_type))
    as_array = float(
        accumulation_ratio_polyprotic(np.array([3.5, 8.2]), 5.0, 7.4, ion_type)
    )
    assert as_tuple == pytest.approx(as_list, rel=1e-12)
    assert as_array == pytest.approx(as_list, rel=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_inputs_are_not_mutated(ion_type):
    pKas = [3.5, 8.2, 9.9]
    copy = list(pKas)
    accumulation_ratio_polyprotic(pKas, 5.0, 7.4, ion_type)
    assert pKas == copy


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_repeated_calls_are_deterministic(ion_type):
    first = float(accumulation_ratio_polyprotic([3.5, 8.2], 5.0, 7.4, ion_type))
    second = float(accumulation_ratio_polyprotic([3.5, 8.2], 5.0, 7.4, ion_type))
    assert first == second


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_small_ph_change_gives_small_ratio_change(ion_type):
    # The ratio is continuous in pH: two nearly identical inside pH values
    # cannot give wildly different ratios.
    a = float(accumulation_ratio_polyprotic([3.5, 8.2], 7.400, 7.4, ion_type))
    b = float(accumulation_ratio_polyprotic([3.5, 8.2], 7.401, 7.4, ion_type))
    assert b == pytest.approx(a, rel=1e-2)


# NOT SETTLED: the ratio total_in/total_out has no formula in the docstring — is it the pH-partition result in which only the fully neutral species crosses the membrane, and are the pKas to be read as sequential macroscopic constants in the order given?
# NOT SETTLED: the accepted strings for ion_type are never listed — are they "acid"/"base", and what happens for a zwitterion or an ampholyte, which a polyprotic drug may well be?
