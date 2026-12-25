import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [2.0, 4.5, 7.4, 9.0, 12.0])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # pH = pKa: 1 / (1 + 10**0) = 1/2
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 4.4, 1.0 / 1001.0),    # 1 / (1 + 10**(7.4 - 4.4)) = 1 / (1 + 1000)
        (7.4, 6.4, 1.0 / 11.0),      # 1 / (1 + 10**(7.4 - 6.4)) = 1 / (1 + 10)
        (4.4, 5.4, 10.0 / 11.0),     # 1 / (1 + 10**(4.4 - 5.4)) = 1 / (1 + 0.1)
        (2.0, 5.0, 1000.0 / 1001.0), # 1 / (1 + 10**(2 - 5)) = 1 / (1 + 0.001)
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (7.4, 9.4, 1.0 / 101.0),     # 1 / (1 + 10**(9.4 - 7.4)) = 1 / (1 + 100)
        (7.4, 8.4, 1.0 / 11.0),      # 1 / (1 + 10**(8.4 - 7.4)) = 1 / (1 + 10)
        (7.4, 6.4, 10.0 / 11.0),     # 1 / (1 + 10**(6.4 - 7.4)) = 1 / (1 + 0.1)
        (11.0, 8.0, 1000.0 / 1001.0),# 1 / (1 + 10**(8 - 11)) = 1 / (1 + 0.001)
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("pH", [1.0, 4.5, 7.4, 10.0, 13.0])
@pytest.mark.parametrize("pKa", [3.0, 7.4, 11.0])
def test_neutral_drug_is_fully_permeant(pH, pKa):
    # neutral drug: f_neutral = 1 at any pH and pKa
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("pH", [2.0, 5.0, 7.4, 9.0, 12.0])
def test_acid_and_base_fractions_sum_to_one_for_same_pka(pH):
    # 1/(1 + 10**d) + 1/(1 + 10**(-d)) = 1, where d = pH - pKa
    total = neutral_fraction(pH, 6.0, "acid") + neutral_fraction(pH, 6.0, "base")
    assert total == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("ion_type, direction", [("acid", -1.0), ("base", 1.0)])
def test_fraction_is_monotonic_in_ph_and_bounded(ion_type, direction):
    # raising pH ionises an acid (fraction falls) and de-ionises a base (fraction rises)
    values = np.array(
        [neutral_fraction(float(pH), 7.0, ion_type) for pH in np.linspace(2.0, 12.0, 41)]
    )
    assert np.all(direction * np.diff(values) > 0.0)
    assert np.all((values > 0.0) & (values < 1.0))


# NOT SETTLED: the accepted `ion_type` strings are not listed (these tests assume "acid", "base" and "neutral"); which exact values should the function accept?
