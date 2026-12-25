import numpy as np
import pytest

from cellsim.cell.partitioning import neutral_fraction


@pytest.mark.parametrize("ion_type", ["acid", "base"])
@pytest.mark.parametrize("pKa", [2.0, 4.5, 7.4, 9.8, 12.0])
def test_half_ionised_when_ph_equals_pka(ion_type, pKa):
    # stated: at pH = pKa, f_neutral = 0.5
    assert neutral_fraction(pKa, pKa, ion_type) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (5.4, 4.4, 0.09090909090909091),    # 1 / (1 + 10**1) = 1/11
        (6.4, 4.4, 0.009900990099009901),   # 1 / (1 + 10**2) = 1/101
        (7.4, 4.4, 0.000999000999000999),   # 1 / (1 + 10**3) = 1/1001
        (3.4, 4.4, 0.9090909090909091),     # 1 / (1 + 10**-1) = 10/11
        (2.4, 4.4, 0.9900990099009901),     # 1 / (1 + 10**-2) = 100/101
    ],
)
def test_acid_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "pH, pKa, expected",
    [
        (8.4, 9.4, 0.09090909090909091),    # 1 / (1 + 10**1) = 1/11
        (7.4, 9.4, 0.009900990099009901),   # 1 / (1 + 10**2) = 1/101
        (6.4, 9.4, 0.000999000999000999),   # 1 / (1 + 10**3) = 1/1001
        (10.4, 9.4, 0.9090909090909091),    # 1 / (1 + 10**-1) = 10/11
        (11.4, 9.4, 0.9900990099009901),    # 1 / (1 + 10**-2) = 100/101
    ],
)
def test_base_follows_henderson_hasselbalch(pH, pKa, expected):
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(expected, rel=1e-9)


def test_acid_non_integer_offset():
    pKa = 5.0
    pH = pKa + np.log10(2.0)
    # 1 / (1 + 10**log10(2)) = 1 / (1 + 2) = 1/3
    assert neutral_fraction(pH, pKa, "acid") == pytest.approx(1.0 / 3.0, rel=1e-9)


def test_base_non_integer_offset():
    pKa = 8.0
    pH = pKa + np.log10(3.0)
    # 1 / (1 + 10**-log10(3)) = 1 / (1 + 1/3) = 3/4
    assert neutral_fraction(pH, pKa, "base") == pytest.approx(0.75, rel=1e-9)


@pytest.mark.parametrize("pH", [1.0, 4.5, 7.4, 10.0, 13.0])
@pytest.mark.parametrize("pKa", [2.0, 7.4, 12.0])
def test_neutral_drug_is_fully_permeant(pH, pKa):
    # stated: a neutral drug always has f_neutral = 1
    assert neutral_fraction(pH, pKa, "neutral") == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("offset", [-3.0, -1.3, 0.0, 0.7, 2.5])
def test_acid_and_base_mirror_each_other_about_pka(offset):
    pKa = 7.0
    acid = neutral_fraction(pKa + offset, pKa, "acid")
    base = neutral_fraction(pKa - offset, pKa, "base")
    # both equal 1 / (1 + 10**offset)
    assert acid == pytest.approx(base, rel=1e-9)


@pytest.mark.parametrize("ion_type, direction", [("acid", -1), ("base", 1)])
def test_fraction_is_monotonic_in_ph_and_bounded(ion_type, direction):
    values = np.array(
        [neutral_fraction(float(pH), 7.0, ion_type) for pH in np.linspace(2.0, 12.0, 41)]
    )
    # an acid ionises as pH rises; a base ionises as pH falls
    assert np.all(direction * np.diff(values) > 0)
    assert np.all((values >= 0.0) & (values <= 1.0))


# NOT SETTLED: the accepted ion_type strings are not listed (these tests assume "acid", "base", "neutral"); which exact values should callers pass?
