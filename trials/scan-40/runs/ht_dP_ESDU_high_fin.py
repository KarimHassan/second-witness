import numpy as np
import pytest

from ht.air_cooler import dP_ESDU_high_fin

# Base case, chosen to give round intermediate values:
# v_max = m/(rho*A_min) = 6/(1.2*0.5) = 10 m/s
# Re_D = rho*v_max*D/mu = 1.2*10*0.02/2.4e-5 = 10000
# q = 0.5*rho*v_max^2 = 0.5*1.2*100 = 60 Pa
# p1/D = 0.05/0.02 = 2.5 (normal pitch), p2/D = 0.04/0.02 = 2 (parallel pitch)
# K_acc = 1 + 0.5^2 = 1.25
BASE = dict(m=6.0, A_min=0.5, A_increase=10.0, flow_area_contraction_ratio=0.5,
            tube_diameter=0.02, pitch_parallel=0.04, pitch_normal=0.05,
            tube_rows=4, rho=1.2, mu=2.4e-5)

# K_f = 4.567 * 10000^-0.242 * 10^0.504 * 2.5^-0.376 * 2^-0.546, approx 0.76146
K_F_BASE = 4.567 * 10000**-0.242 * 10**0.504 * 2.5**-0.376 * 2**-0.546


def call(**changes):
    return dP_ESDU_high_fin(**{**BASE, **changes})


def test_base_case():
    # (1.25 + 4*K_f)*60, approx 257.75 Pa
    expected = (1.25 + 4 * K_F_BASE) * 60
    assert call() == pytest.approx(expected, rel=1e-9)


def test_second_independent_case():
    # v_max = 3/(1.1*0.3) = 100/11 m/s
    # Re_D = 1.1*(100/11)*0.025/2e-5 = 12500
    # q = 0.5*1.1*(100/11)^2 = 500/11 Pa
    # p1/D = 0.06/0.025 = 2.4, p2/D = 0.055/0.025 = 2.2
    # K_acc = 1 + 0.4^2 = 1.16
    K_f = 4.567 * 12500**-0.242 * 15**0.504 * 2.4**-0.376 * 2.2**-0.546
    expected = (1.16 + 6 * K_f) * 500 / 11
    result = dP_ESDU_high_fin(
        m=3.0, A_min=0.3, A_increase=15.0, flow_area_contraction_ratio=0.4,
        tube_diameter=0.025, pitch_parallel=0.055, pitch_normal=0.06,
        tube_rows=6, rho=1.1, mu=2e-5)
    assert result == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 20])
def test_friction_is_per_row_and_acceleration_counted_once(rows):
    # (K_acc + rows*K_f)*q = (1.25 + rows*K_f)*60
    expected = (1.25 + rows * K_F_BASE) * 60
    assert call(tube_rows=rows) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("sigma", [0.2, 0.5, 0.8])
def test_contraction_ratio(sigma):
    # (1 + sigma^2 + 4*K_f)*60; sigma changes only K_acc
    expected = (1 + sigma**2 + 4 * K_F_BASE) * 60
    result = call(flow_area_contraction_ratio=sigma)
    assert result == pytest.approx(expected, rel=1e-9)


def test_area_increase_exponent():
    # A_increase 10 -> 20 multiplies K_f by 2^0.504
    expected = (1.25 + 4 * K_F_BASE * 2**0.504) * 60
    assert call(A_increase=20.0) == pytest.approx(expected, rel=1e-9)


def test_normal_pitch_exponent():
    # p1 0.05 -> 0.10 multiplies K_f by 2^-0.376
    expected = (1.25 + 4 * K_F_BASE * 2**-0.376) * 60
    assert call(pitch_normal=0.10) == pytest.approx(expected, rel=1e-9)


def test_parallel_pitch_exponent():
    # p2 0.04 -> 0.08 multiplies K_f by 2^-0.546
    expected = (1.25 + 4 * K_F_BASE * 2**-0.546) * 60
    assert call(pitch_parallel=0.08) == pytest.approx(expected, rel=1e-9)


def test_viscosity_enters_through_reynolds_number():
    # mu doubled: Re = 5000, K_f multiplied by 2^0.242, q unchanged at 60
    expected = (1.25 + 4 * K_F_BASE * 2**0.242) * 60
    assert call(mu=4.8e-5) == pytest.approx(expected, rel=1e-9)


def test_mass_flow_scaling():
    # m doubled: v = 20, Re = 20000, q = 240, K_f multiplied by 2^-0.242
    expected = (1.25 + 4 * K_F_BASE * 2**-0.242) * 240
    assert call(m=12.0) == pytest.approx(expected, rel=1e-9)


def test_minimum_area_sets_velocity():
    # A_min doubled: v = 5, Re = 5000, q = 15, K_f multiplied by 2^0.242
    expected = (1.25 + 4 * K_F_BASE * 2**0.242) * 15
    assert call(A_min=1.0) == pytest.approx(expected, rel=1e-9)


def test_density_at_fixed_mass_flow():
    # rho doubled: v = 5, Re = 2.4*5*0.02/2.4e-5 = 10000, q = 0.5*2.4*25 = 30
    expected = (1.25 + 4 * K_F_BASE) * 30
    assert call(rho=2.4) == pytest.approx(expected, rel=1e-9)


def test_diameter_and_pitches_scaled_together():
    # D, p1, p2 doubled: pitch ratios unchanged, Re = 20000, q = 60
    expected = (1.25 + 4 * K_F_BASE * 2**-0.242) * 60
    result = call(tube_diameter=0.04, pitch_normal=0.10, pitch_parallel=0.08)
    assert result == pytest.approx(expected, rel=1e-9)


def test_returns_finite_positive_scalar():
    # Base case is approx 257.75 Pa, from (1.25 + 4*0.76146)*60
    result = call()
    assert np.isscalar(result)
    assert np.isfinite(result)
    assert result > 0

# NOT SETTLED: K_acc = 1 + sigma^2 adds a loss even though a single bulk density implies no flow acceleration (I would expect a density-change factor in an acceleration term). Does the cited source intend this full term for isothermal flow?
# NOT SETTLED: At m = 0, Re_D^-0.242 is undefined although the pressure drop tends to zero. Should the function return 0 or raise an error?
