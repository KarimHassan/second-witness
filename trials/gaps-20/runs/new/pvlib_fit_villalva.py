import numpy as np
import pytest

from pvlib.ivtools.sdm.villalva import fit_villalva

# Kyocera KC200GT, the worked example in Villalva et al. (2009)
KC200GT = dict(v_mp=26.3, i_mp=7.61, v_oc=32.9, i_sc=8.21,
               alpha_sc=0.00318, beta_voc=-0.123, cells_in_series=54,
               diode_factor=1.3)

K_OVER_Q = 1.380649e-23 / 1.602176634e-19  # 8.617333e-5 V/K


@pytest.fixture(scope="module")
def fit():
    return fit_villalva(**KC200GT)


def _max_power(p):
    # Parametrize the single-diode equation by diode voltage vd:
    # I = IL - I0*(exp(vd/a) - 1) - vd/Rsh,  V = vd - I*Rs
    vd = np.linspace(0.0, 35.0, 1_000_001)
    i = (p["I_L_ref"] - p["I_o_ref"] * np.expm1(vd / p["a_ref"])
         - vd / p["R_sh_ref"])
    v = vd - i * p["R_s"]
    power = v * i
    k = np.argmax(power)
    return v[k], power[k]


def test_returns_documented_keys(fit):
    expected = {"I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "a_ref", "alpha_sc",
                "beta_voc", "i_sc_ref", "v_oc_ref", "irrad_ref", "temp_ref"}
    assert expected <= set(fit)


def test_datasheet_values_passed_through(fit):
    assert fit["alpha_sc"] == pytest.approx(0.00318)
    assert fit["beta_voc"] == pytest.approx(-0.123)
    assert fit["i_sc_ref"] == pytest.approx(8.21)
    assert fit["v_oc_ref"] == pytest.approx(32.9)
    assert fit["irrad_ref"] == pytest.approx(1000.0)
    assert fit["temp_ref"] == pytest.approx(25.0)


def test_modified_ideality_factor(fit):
    # a_ref = n*Ns*k*T/q = 1.3*54*8.617333e-5*298.15 = 1.803619 V
    expected = 1.3 * 54 * K_OVER_Q * 298.15
    assert fit["a_ref"] == pytest.approx(expected, rel=1e-4)


def test_saturation_current(fit):
    # Villalva eq. (7) at reference: I0 = Isc/(exp(Voc/a_ref) - 1)
    # = 8.21/(exp(32.9/1.803619) - 1), about 9.8e-8 A
    a = 1.3 * 54 * K_OVER_Q * 298.15
    expected = 8.21 / np.expm1(32.9 / a)
    assert fit["I_o_ref"] == pytest.approx(expected, rel=2e-3)


def test_photocurrent_relation(fit):
    # Villalva eq. (10): IL = Isc*(Rsh + Rs)/Rsh
    expected = 8.21 * (fit["R_sh_ref"] + fit["R_s"]) / fit["R_sh_ref"]
    assert fit["I_L_ref"] == pytest.approx(expected, rel=1e-4)


def test_curve_passes_through_datasheet_mpp(fit):
    # Rsh is chosen so that I(Vmp) = Imp = 7.61 A
    vd = 26.3 + 7.61 * fit["R_s"]
    current = (fit["I_L_ref"] - fit["I_o_ref"] * np.expm1(vd / fit["a_ref"])
               - vd / fit["R_sh_ref"])
    assert current == pytest.approx(7.61, rel=1e-4)


def test_modeled_max_power_matches_datasheet(fit):
    v, p = _max_power(fit)
    # Pmp = 26.3*7.61 = 200.143 W, located at Vmp = 26.3 V
    assert p == pytest.approx(200.143, rel=1e-4)
    assert v == pytest.approx(26.3, abs=0.2)


def test_published_kc200gt_parameters(fit):
    # Values reported by Villalva et al. (2009) for the KC200GT
    assert fit["R_s"] == pytest.approx(0.221, abs=0.005)
    assert fit["R_sh_ref"] == pytest.approx(415.405, rel=0.05)
    assert fit["I_L_ref"] == pytest.approx(8.214, abs=0.002)
    assert fit["I_o_ref"] == pytest.approx(9.825e-8, rel=0.02)


def test_nondefault_reference_conditions():
    result = fit_villalva(**KC200GT, temp_ref=45.0, irrad_ref=800.0)
    # a_ref = 1.3*54*8.617333e-5*(45 + 273.15) = 1.924608 V
    a = 1.3 * 54 * K_OVER_Q * 318.15
    assert result["a_ref"] == pytest.approx(a, rel=1e-4)
    # I0 = 8.21/(exp(32.9/a) - 1)
    assert result["I_o_ref"] == pytest.approx(8.21 / np.expm1(32.9 / a),
                                              rel=2e-3)
    assert result["temp_ref"] == pytest.approx(45.0)
    assert result["irrad_ref"] == pytest.approx(800.0)


def test_rs_max_limits_series_resistance():
    # The unconstrained optimum is about 0.221 ohm, so the closest
    # power match on [0, 0.1] is at the upper end of the sweep
    result = fit_villalva(**KC200GT, rs_max=0.1)
    assert result["R_s"] <= 0.1 + 1e-9
    assert result["R_s"] == pytest.approx(0.1, abs=2e-4)


def test_rs_step_sets_sweep_grid():
    # Sweep starts at zero, so R_s is an integer multiple of rs_step
    result = fit_villalva(**KC200GT, rs_step=0.05)
    multiple = result["R_s"] / 0.05
    assert multiple == pytest.approx(round(multiple), abs=1e-8)
    # nearest grid points around the optimum of about 0.221 ohm
    assert 0.2 - 1e-9 <= result["R_s"] <= 0.25 + 1e-9


def test_nonpositive_minimum_shunt_resistance_raises():
    # Rsh_min = Vmp/(Isc - Imp) - (Voc - Vmp)/Imp
    # = 5/(8 - 2) - (40 - 5)/2 = 0.833 - 17.5 = -16.67 ohm
    with pytest.raises(ValueError):
        fit_villalva(v_mp=5.0, i_mp=2.0, v_oc=40.0, i_sc=8.0,
                     alpha_sc=0.003, beta_voc=-0.12, cells_in_series=60,
                     diode_factor=1.3)
