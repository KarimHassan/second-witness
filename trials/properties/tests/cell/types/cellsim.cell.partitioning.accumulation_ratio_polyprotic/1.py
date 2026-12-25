import math

import numpy as np
import pytest

from cellsim.cell.partitioning import accumulation_ratio_polyprotic


ION_TYPES = ("acid", "base")


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pKas", [[4.0], [7.0], [4.0, 9.0], [3.5, 7.2, 10.1]])
def test_no_ph_gradient_gives_unity(pKas, ion_type):
    # pH_in == pH_out -> the two compartments are identical, so every
    # species has the same concentration on both sides and
    # total_in/total_out = 1.0  (x / x = 1.0 for any x > 0)
    r = accumulation_ratio_polyprotic(pKas, 7.4, 7.4, ion_type)
    assert r == pytest.approx(1.0, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pH", [4.0, 6.5, 7.4, 9.0])
def test_no_ph_gradient_gives_unity_across_ph_values(pH, ion_type):
    # Same argument as above at several common pH values: identical
    # compartments -> total_in/total_out = 1.0
    r = accumulation_ratio_polyprotic([5.0, 8.0], pH, pH, ion_type)
    assert r == pytest.approx(1.0, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_returns_finite_positive_float(ion_type):
    r = accumulation_ratio_polyprotic([4.5, 8.5], 5.0, 7.4, ion_type)
    assert isinstance(r, float)
    assert math.isfinite(r)
    # a ratio of two positive total concentrations is strictly positive
    assert r > 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_is_deterministic(ion_type):
    a = accumulation_ratio_polyprotic([4.0, 9.0], 5.2, 7.4, ion_type)
    b = accumulation_ratio_polyprotic([4.0, 9.0], 5.2, 7.4, ion_type)
    assert a == b


@pytest.mark.parametrize("ion_type", ION_TYPES)
@pytest.mark.parametrize("pH_in,pH_out", [(5.0, 7.4), (7.4, 5.0), (6.8, 8.2)])
def test_swapping_compartments_inverts_the_ratio(pH_in, pH_out, ion_type):
    # total_in/total_out and total_out/total_in are reciprocals:
    # (A/B) * (B/A) = 1.0
    forward = accumulation_ratio_polyprotic([4.0, 9.0], pH_in, pH_out, ion_type)
    backward = accumulation_ratio_polyprotic([4.0, 9.0], pH_out, pH_in, ion_type)
    assert forward * backward == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_ratio_is_monotone_in_internal_ph(ion_type):
    # The ratio depends on pH_in only through the speciation of the drug
    # inside, so it must move in one direction as pH_in is swept.
    pKas = [5.0, 8.0]
    pH_out = 7.4
    values = [
        accumulation_ratio_polyprotic(pKas, pH_in, pH_out, ion_type)
        for pH_in in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    ]
    increasing = all(b > a for a, b in zip(values, values[1:]))
    decreasing = all(b < a for a, b in zip(values, values[1:]))
    assert increasing or decreasing


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_ratio_is_monotone_in_external_ph(ion_type):
    pKas = [5.0, 8.0]
    pH_in = 6.0
    values = [
        accumulation_ratio_polyprotic(pKas, pH_in, pH_out, ion_type)
        for pH_out in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
    ]
    increasing = all(b > a for a, b in zip(values, values[1:]))
    decreasing = all(b < a for a, b in zip(values, values[1:]))
    assert increasing or decreasing


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_crossing_unity_at_equal_ph(ion_type):
    # The ratio equals 1.0 only when there is no gradient, so values taken
    # on opposite sides of pH_in == pH_out must straddle 1.0:
    # one of them > 1.0 and the other < 1.0.
    pKas = [5.0, 8.0]
    pH_out = 7.0
    below = accumulation_ratio_polyprotic(pKas, 6.0, pH_out, ion_type)
    at = accumulation_ratio_polyprotic(pKas, 7.0, pH_out, ion_type)
    above = accumulation_ratio_polyprotic(pKas, 8.0, pH_out, ion_type)
    assert at == pytest.approx(1.0, rel=1e-12, abs=1e-12)  # x / x = 1.0
    assert (below - 1.0) * (above - 1.0) < 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_pka_order_does_not_change_result(ion_type):
    # A set of macroscopic pKas describes the same drug however it is
    # listed, so the total/total ratio must not depend on the ordering.
    ascending = accumulation_ratio_polyprotic([4.0, 7.0, 10.0], 5.5, 7.4, ion_type)
    shuffled = accumulation_ratio_polyprotic([10.0, 4.0, 7.0], 5.5, 7.4, ion_type)
    descending = accumulation_ratio_polyprotic([10.0, 7.0, 4.0], 5.5, 7.4, ion_type)
    assert shuffled == pytest.approx(ascending, rel=1e-12)
    assert descending == pytest.approx(ascending, rel=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_accepts_numpy_array_of_pkas(ion_type):
    as_list = accumulation_ratio_polyprotic([4.0, 9.0], 5.0, 7.4, ion_type)
    as_array = accumulation_ratio_polyprotic(
        np.array([4.0, 9.0]), 5.0, 7.4, ion_type
    )
    assert float(as_array) == pytest.approx(as_list, rel=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_accepts_tuple_of_pkas(ion_type):
    as_list = accumulation_ratio_polyprotic([4.0, 9.0], 5.0, 7.4, ion_type)
    as_tuple = accumulation_ratio_polyprotic((4.0, 9.0), 5.0, 7.4, ion_type)
    assert as_tuple == pytest.approx(as_list, rel=1e-12)


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_acid_and_base_move_in_opposite_directions(ion_type):
    # Whatever the sign convention, an acid and a base cannot both
    # accumulate in the same compartment for the same pH gradient:
    # with pH_in < pH_out one must give a ratio > 1 and the other < 1.
    pKas = [5.0, 8.0]
    acid = accumulation_ratio_polyprotic(pKas, 5.5, 7.4, "acid")
    base = accumulation_ratio_polyprotic(pKas, 5.5, 7.4, "base")
    assert (acid - 1.0) * (base - 1.0) < 0.0


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_ratio_grows_with_gradient_size(ion_type):
    # Moving pH_in further from pH_out can only push the ratio further
    # from 1.0 (in whichever direction this ion_type goes).
    pKas = [5.0, 8.0]
    pH_out = 7.4
    near = accumulation_ratio_polyprotic(pKas, 7.0, pH_out, ion_type)
    far = accumulation_ratio_polyprotic(pKas, 4.0, pH_out, ion_type)
    assert abs(math.log10(far)) > abs(math.log10(near))


@pytest.mark.parametrize("ion_type", ION_TYPES)
def test_unknown_ion_type_is_rejected(ion_type):
    with pytest.raises(Exception):
        accumulation_ratio_polyprotic([5.0, 8.0], 5.0, 7.4, "not_an_ion_type")

# NOT SETTLED: the ratio itself has no formula in the docstring — which speciation model (stepwise Henderson–Hasselbalch macroscopic pKas, neutral-species-only permeability, binding/volume terms?) defines total_in and total_out?
# NOT SETTLED: ion_type has no stated vocabulary — which exact strings are accepted ("acid"/"base", "zwitterion", "ampholyte", "neutral"), and are they case-sensitive?
