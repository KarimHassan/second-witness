import numpy as np
import pytest

from ht.boiling_plate import h_boiling_Amalfi

# Definitions used below:
#   G     = m / A_channel_flow
#   Bo    = q / (G * Hvap)
#   Bd    = (rhol - rhog) * g * Dh**2 / sigma
#   rho_m = 1 / (x/rhog + (1 - x)/rhol)      (homogeneous density)
#   Re_g  = G * x * Dh / mug
#   Re_lo = G * Dh / mul
#   beta/beta_max = chevron_angle / 45       (as documented)

G_STANDARD = 9.80665

# Bd = (567 - 18.09)*9.80665*0.00172**2/0.02 = 0.796, so the small-Bd branch applies
SMALL = dict(m=3e-5, x=0.4, Dh=0.00172, rhol=567.0, rhog=18.09, mul=156e-6,
             mug=7.11e-6, kl=0.086, Hvap=9e5, sigma=0.02, q=1e5,
             A_channel_flow=0.0003)

# Bd = (600 - 20)*9.80665*0.005**2/0.01 = 14.22, so the large-Bd branch applies
LARGE = dict(m=0.02, x=0.3, Dh=0.005, rhol=600.0, rhog=20.0, mul=2e-4,
             mug=1e-5, kl=0.09, Hvap=3e5, sigma=0.01, q=2e4,
             A_channel_flow=0.001)


def expected_small(p, angle=45.0):
    G = p["m"] / p["A_channel_flow"]
    rho_m = 1.0 / (p["x"] / p["rhog"] + (1.0 - p["x"]) / p["rhol"])
    We = G**2 * p["Dh"] / (rho_m * p["sigma"])
    Bo = q_over = p["q"] / (G * p["Hvap"])
    return (982.0 * p["kl"] / p["Dh"] * (angle / 45.0)**1.101 * We**0.315
            * (p["rhol"] / p["rhog"])**-0.224 * Bo**0.320)


def expected_large(p, angle=45.0):
    G = p["m"] / p["A_channel_flow"]
    Re_g = G * p["x"] * p["Dh"] / p["mug"]
    Re_lo = G * p["Dh"] / p["mul"]
    Bd = (p["rhol"] - p["rhog"]) * G_STANDARD * p["Dh"]**2 / p["sigma"]
    Bo = p["q"] / (G * p["Hvap"])
    return (18.495 * p["kl"] / p["Dh"] * (angle / 45.0)**0.248 * Re_g**0.135
            * Re_lo**0.351 * (p["rhol"] / p["rhog"])**-0.223 * Bd**0.235
            * Bo**0.198)


def test_small_bond_number_value():
    # G = 0.1; rho_m = 43.159; We = 1.9926e-5; Bo = 1.11111; rhol/rhog = 31.343
    # h = 982*(0.086/0.00172)*We**0.315*31.343**-0.224*1.11111**0.320 = 776.08
    assert h_boiling_Amalfi(**SMALL) == pytest.approx(776.078, rel=1e-5)


def test_large_bond_number_value():
    # G = 20; Re_g = 3000; Re_lo = 500; Bd = 14.22; Bo = 1/300; rhol/rhog = 30
    # h = 18.495*18*3000**0.135*500**0.351*30**-0.223*14.22**0.235
    #     *(1/300)**0.198 = 2455.5
    assert h_boiling_Amalfi(**LARGE) == pytest.approx(2455.5, rel=1e-3)


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0])
def test_small_bond_number_chevron_angles(angle):
    # 776.08*(angle/45)**1.101: 30 -> 496.6; 45 -> 776.1; 60 -> 1065.4
    result = h_boiling_Amalfi(chevron_angle=angle, **SMALL)
    assert result == pytest.approx(expected_small(SMALL, angle), rel=1e-7)


@pytest.mark.parametrize("angle", [30.0, 45.0, 60.0])
def test_large_bond_number_chevron_angles(angle):
    # 2455.5*(angle/45)**0.248: 30 -> 2220.6; 45 -> 2455.5; 60 -> 2637.1
    result = h_boiling_Amalfi(chevron_angle=angle, **LARGE)
    assert result == pytest.approx(expected_large(LARGE, angle), rel=5e-4)


def test_default_chevron_angle_is_45_degrees():
    # The signature gives chevron_angle = 45.0
    assert h_boiling_Amalfi(**LARGE) == pytest.approx(
        h_boiling_Amalfi(chevron_angle=45.0, **LARGE), rel=1e-12)


@pytest.mark.parametrize("Bd", [3.8, 4.2])
def test_branch_selection_either_side_of_bond_number_4(Bd):
    # sigma = (600 - 20)*9.80665*0.005**2/Bd gives the requested Bond number.
    # Bd = 3.8 must use the We-based equation; Bd = 4.2 the Re-based one.
    p = dict(LARGE, sigma=580.0 * G_STANDARD * 0.005**2 / Bd)
    expected = expected_small(p) if Bd < 4 else expected_large(p)
    assert h_boiling_Amalfi(**p) == pytest.approx(expected, rel=5e-4)


@pytest.mark.parametrize("x", [0.05, 0.5, 0.95, 1.0])
def test_small_bond_number_quality_range(x):
    # Quality enters only through rho_m, so h is proportional to rho_m**-0.315
    p = dict(SMALL, x=x)
    assert h_boiling_Amalfi(**p) == pytest.approx(expected_small(p), rel=1e-7)


@pytest.mark.parametrize("x", [0.05, 0.5, 0.95, 1.0])
def test_large_bond_number_quality_range(x):
    # Quality enters only through Re_g, so h = 2455.5*(x/0.3)**0.135
    p = dict(LARGE, x=x)
    assert h_boiling_Amalfi(**p) == pytest.approx(
        2455.5 * (x / 0.3)**0.135, rel=1e-3)


@pytest.mark.parametrize("base, exponent", [(SMALL, 0.320), (LARGE, 0.198)])
def test_heat_flux_dependence(base, exponent):
    # q enters only through Bo, so doubling q multiplies h by 2**exponent:
    # 2**0.320 = 1.2483; 2**0.198 = 1.1471
    ratio = (h_boiling_Amalfi(**dict(base, q=2 * base["q"]))
             / h_boiling_Amalfi(**base))
    assert ratio == pytest.approx(np.power(2.0, exponent), rel=1e-9)


@pytest.mark.parametrize("base", [SMALL, LARGE])
def test_depends_on_mass_flux_not_separate_flow_and_area(base):
    # G = m/A_channel_flow is unchanged when both are multiplied by 7
    scaled = dict(base, m=7 * base["m"],
                  A_channel_flow=7 * base["A_channel_flow"])
    assert h_boiling_Amalfi(**scaled) == pytest.approx(
        h_boiling_Amalfi(**base), rel=1e-9)

# NOT SETTLED: The documentation sets beta_max = 45 degrees, but my recollection is that Amalfi et al. use 70 degrees (unverified here). Which does the paper give? If 70, h is multiplied by (45/70)**1.101 = 0.615 for Bd < 4 and (45/70)**0.248 = 0.896 for Bd >= 4, and the chevron-dependent expected values above are wrong.
# NOT SETTLED: For Bd >= 4 and x = 0, the Re_g**0.135 factor makes h = 0 despite a nonzero heat flux. Is that intended, or should there be a lower quality limit or a single-phase fallback?
