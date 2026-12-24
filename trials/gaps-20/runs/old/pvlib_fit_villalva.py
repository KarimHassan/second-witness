import numpy as np
import pytest

from pvlib.ivtools.sdm.villalva import fit_villalva

# Kyocera KC200GT, the worked example in Villalva et al. (2009)
KC200GT = dict(v_mp=26.3, i_mp=7.61, v_oc=32.9, i_sc=8.21,
               alpha_sc=0.0032, beta_voc=-0.123, cells_in_series=54,
               diode_factor=1.3)


@pytest.fixture(scope="module")
def params():
    return fit_villalva(**KC200GT)


def max_power(p):
    # Parametrize by diode voltage Vd = V + I*Rs, which makes I explicit:
    # I = IL - I0*(exp(Vd/a) - 1) - Vd/Rsh,  V = Vd - I*Rs
    vd = np.linspace(0.0, 1.05 * p["v_oc_ref"], 400001)
    i = (p["I_L_ref"] - p["I_o_ref"] * np.expm1(vd / p["a_ref"])
         - vd / p["R_sh_ref"])
    v = vd - i * p["R_s"]
    return np.max(v * i)


def test_returns_documented_keys(params):
    expected = {"I_L_ref", "I_o_ref", "R_s", "R_sh_ref", "a_ref", "alpha_sc",
                "beta_voc", "i_sc_ref", "v_oc_ref", "irrad_ref", "temp_ref"}
    assert set(params) == expected


def test_datasheet_and_reference_values_pass_through(params):
    assert params["alpha_sc"] == pytest.approx(0.0032)
    assert params["beta_voc"] == pytest.approx(-0.123)
    assert params["i_sc_ref"] == pytest.approx(8.21)
    assert params["v_oc_ref"] == pytest.approx(32.9)
    assert params["irrad_ref"] == pytest.approx(1000.0)
    assert params["temp_ref"] == pytest.approx(25.0)


def test_a_ref(params):
    # k/q = 8.617333e-5 V/K; T = 298.15 K; k*T/q = 0.02569258 V
    # a_ref = 1.3 * 54 * 0.02569258 = 1.803619 V
    assert params["a_ref"] == pytest.approx(1.803619, rel=1e-5)


def test_a_ref_uses_temp_ref():
    p = fit_villalva(**KC200GT, temp_ref=50.0, irrad_ref=800.0, rs_step=0.001)
    # T = 323.15 K; a_ref = 1.3 * 54 * 8.617333e-5 * 323.15 = 1.954854 V
    assert p["a_ref"] == pytest.approx(1.954854, rel=1e-5)
    assert p["temp_ref"] == pytest.approx(50.0)
    assert p["irrad_ref"] == pytest.approx(800.0)


def test_saturation_current(params):
    # I0 = Isc / (exp(Voc/a_ref) - 1)
    # Voc/a_ref = 32.9 / 1.803619 = 18.24110; exp = 8.3562e7
    # I0 = 8.21 / 8.3562e7 = 9.825e-8 A
    assert params["I_o_ref"] == pytest.approx(9.825e-8, rel=2e-3)


def test_series_resistance_matches_paper(params):
    # Villalva et al. (2009), KC200GT adjusted parameters: Rs = 0.221 ohm
    assert params["R_s"] == pytest.approx(0.221, abs=2e-3)


def test_shunt_resistance_matches_paper(params):
    # Villalva et al. (2009), KC200GT adjusted parameters: Rp = 415.405 ohm
    assert params["R_sh_ref"] == pytest.approx(415.405, rel=2e-2)


def test_photocurrent_matches_paper(params):
    # IL = Isc*(Rsh + Rs)/Rsh = 8.21*(415.405 + 0.221)/415.405 = 8.21437 A
    assert params["I_L_ref"] == pytest.approx(8.21437, abs=5e-4)


def test_photocurrent_consistent_with_resistances(params):
    # IL = Isc * (1 + Rs/Rsh)
    expected = 8.21 * (1.0 + params["R_s"] / params["R_sh_ref"])
    assert params["I_L_ref"] == pytest.approx(expected, abs=1e-4)


def test_curve_passes_through_datasheet_mpp(params):
    # Rsh is chosen so that I(Vmp) = Imp = 7.61 A
    vd = 26.3 + 7.61 * params["R_s"]
    current = (params["I_L_ref"]
               - params["I_o_ref"] * np.expm1(vd / params["a_ref"])
               - vd / params["R_sh_ref"])
    assert current == pytest.approx(7.61, abs=1e-4)


def test_model_maximum_power_matches_datasheet(params):
    # Pmp = 26.3 * 7.61 = 200.143 W
    assert max_power(params) == pytest.approx(200.143, abs=0.02)


def test_second_module_maximum_power_and_a_ref():
    p = fit_villalva(v_mp=30.0, i_mp=8.0, v_oc=37.0, i_sc=8.6,
                     alpha_sc=0.004, beta_voc=-0.12, cells_in_series=60,
                     diode_factor=1.2)
    # a_ref = 1.2 * 60 * 0.02569258 = 1.849866 V
    assert p["a_ref"] == pytest.approx(1.849866, rel=1e-5)
    # Pmp = 30 * 8 = 240 W
    assert max_power(p) == pytest.approx(240.0, abs=0.03)


def test_zero_rs_max_gives_zero_series_resistance_solution():
    p = fit_villalva(**KC200GT, rs_max=0.0)
    # a_ref = 1.803619; I0 = 8.21/expm1(32.9/a_ref); at Rs = 0, IL = Isc
    a = 1.3 * 54 * 1.380649e-23 * 298.15 / 1.602176634e-19
    i0 = 8.21 / np.expm1(32.9 / a)
    # Rsh = Vmp / (Isc - I0*(exp(Vmp/a) - 1) - Imp)
    rsh = 26.3 / (8.21 - i0 * np.expm1(26.3 / a) - 7.61)
    assert p["R_s"] == pytest.approx(0.0, abs=1e-12)
    assert p["I_L_ref"] == pytest.approx(8.21, rel=1e-6)
    assert p["R_sh_ref"] == pytest.approx(rsh, rel=1e-5)


def test_series_resistance_is_multiple_of_step():
    p = fit_villalva(**KC200GT, rs_step=0.001)
    steps = p["R_s"] / 0.001
    assert steps == pytest.approx(round(steps), abs=1e-6)
    assert p["R_s"] == pytest.approx(0.221, abs=2e-3)


def test_rs_max_limits_the_sweep():
    # The optimum (about 0.221 ohm) lies above rs_max, so the closest
    # considered value is at the upper end of the sweep
    p = fit_villalva(**KC200GT, rs_step=0.001, rs_max=0.1)
    assert 0.099 - 1e-9 <= p["R_s"] <= 0.1 + 1e-9


def test_nonpositive_minimum_shunt_resistance_raises():
    # Rsh_min = Vmp/(Isc - Imp) - (Voc - Vmp)/Imp
    #         = 10/(8 - 5) - (40 - 10)/5 = 3.333 - 6 = -2.667 ohm
    with pytest.raises(ValueError):
        fit_villalva(v_mp=10.0, i_mp=5.0, v_oc=40.0, i_sc=8.0,
                     alpha_sc=0.004, beta_voc=-0.12, cells_in_series=60,
                     diode_factor=1.2)

# NOT SETTLED: The docstring gives no equation for I_o_ref; I assumed the paper's Isc/(exp(Voc/a_ref)-1), which ignores Voc/R_sh so the modeled Voc falls slightly below v_oc. Is that intended, rather than (I_L - Voc/R_sh)/(exp(Voc/a_ref)-1)?
# NOT SETTLED: The paper's iteration computes I_L from the previous step's R_sh before updating R_sh. Should the returned I_L_ref use the final R_sh (I expect so) or the lagged value?
# NOT SETTLED: If the best R_s lies at or beyond rs_max, should the boundary value be returned (assumed here) or RuntimeError raised, and is rs_max itself included in the sweep?
