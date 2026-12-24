# generated: haiku / doc-only / packed_bed.Ergun
import pytest
from fluids.packed_bed import Ergun


# Reference case used throughout (equation in the docstring, L = 1 unless stated):
#   dp = 8e-4, voidage = 0.4, vs = 1e-3, rho = 1e3, mu = 1e-3
#   Viscous term:  150*mu*(1-e)^2*vs*L / (e^3*dp^2)
#       numerator   = 150*1e-3*0.36*1e-3*1 = 5.4e-5
#       denominator = 0.064*(8e-4)^2       = 0.064*6.4e-7 = 4.096e-8
#       viscous     = 5.4e-5 / 4.096e-8    = 1318.359375
#   Inertial term: 1.75*(1-e)*rho*vs^2*L / (e^3*dp)
#       numerator   = 1.75*0.6*1e3*1e-6*1  = 1.05e-3
#       denominator = 0.064*8e-4           = 5.12e-5
#       inertial    = 1.05e-3 / 5.12e-5    = 20.5078125
#   Total = 1318.359375 + 20.5078125 = 1338.8671875

REF = dict(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
REF_TOTAL = 1338.8671875
REF_VISCOUS = 1318.359375
REF_INERTIAL = 20.5078125


def test_docstring_example_value():
    # 1318.359375 + 20.5078125 = 1338.8671875
    assert Ergun(**REF) == pytest.approx(REF_TOTAL, rel=1e-9)


def test_default_length_is_one():
    # L defaults to 1.0, so omitting L must equal passing L=1.0 explicitly.
    assert Ergun(**REF) == pytest.approx(Ergun(**REF, L=1.0), rel=1e-12)


def test_viscous_term_alone_when_rho_zero():
    # rho = 0 removes the inertial term.
    # 150*1e-3*0.36*1e-3 / (0.064*6.4e-7) = 5.4e-5 / 4.096e-8 = 1318.359375
    args = dict(REF, rho=0.0)
    assert Ergun(**args) == pytest.approx(REF_VISCOUS, rel=1e-9)


def test_inertial_term_alone_when_mu_zero():
    # mu = 0 removes the viscous term.
    # 1.75*0.6*1e3*1e-6 / (0.064*8e-4) = 1.05e-3 / 5.12e-5 = 20.5078125
    args = dict(REF, mu=0.0)
    assert Ergun(**args) == pytest.approx(REF_INERTIAL, rel=1e-9)


def test_small_bed_hand_computed():
    # dp=1, e=0.5, vs=1, rho=1, mu=1, L=1
    # viscous  = 150*1*0.25*1*1 / (0.125*1) = 37.5 / 0.125 = 300
    # inertial = 1.75*0.5*1*1*1 / (0.125*1) = 0.875 / 0.125 = 7
    # total    = 307
    assert Ergun(dp=1.0, voidage=0.5, vs=1.0, rho=1.0, mu=1.0, L=1.0) == pytest.approx(307.0, rel=1e-12)


def test_linear_in_length():
    # Both terms are proportional to L, so doubling L doubles dP.
    # 2 * 1338.8671875 = 2677.734375
    args = dict(REF, L=2.0)
    assert Ergun(**args) == pytest.approx(2 * REF_TOTAL, rel=1e-9)


def test_linear_in_viscosity_for_viscous_term():
    # With rho = 0, dP is proportional to mu. Doubling mu: 2 * 1318.359375 = 2636.71875
    args = dict(REF, rho=0.0, mu=2e-3)
    assert Ergun(**args) == pytest.approx(2 * REF_VISCOUS, rel=1e-9)


def test_quadratic_in_superficial_velocity_for_inertial_term():
    # With mu = 0, dP is proportional to vs^2. Doubling vs: 4 * 20.5078125 = 82.03125
    args = dict(REF, mu=0.0, vs=2e-3)
    assert Ergun(**args) == pytest.approx(4 * REF_INERTIAL, rel=1e-9)


def test_viscous_term_scales_with_inverse_square_of_diameter():
    # Viscous term ~ 1/dp^2. Halving dp: 4 * 1318.359375 = 5273.4375
    args = dict(REF, rho=0.0, dp=REF["dp"] / 2)
    assert Ergun(**args) == pytest.approx(4 * REF_VISCOUS, rel=1e-9)


def test_inertial_term_scales_with_inverse_diameter():
    # Inertial term ~ 1/dp. Halving dp: 2 * 20.5078125 = 41.015625
    args = dict(REF, mu=0.0, dp=REF["dp"] / 2)
    assert Ergun(**args) == pytest.approx(2 * REF_INERTIAL, rel=1e-9)


def test_zero_velocity_gives_zero_pressure_drop():
    # vs = 0: both terms are proportional to vs.
    args = dict(REF, vs=0.0)
    assert Ergun(**args) == pytest.approx(0.0, abs=1e-15)


def test_zero_length_gives_zero_pressure_drop():
    # L = 0: both terms are proportional to L.
    args = dict(REF, L=0.0)
    assert Ergun(**args) == pytest.approx(0.0, abs=1e-15)


def test_full_voidage_gives_zero_pressure_drop():
    # voidage = 1: (1-e) = 0 in both terms, so dP = 0.
    args = dict(REF, voidage=1.0)
    assert Ergun(**args) == pytest.approx(0.0, abs=1e-15)


def test_positive_for_positive_inputs():
    # Every term is positive for positive inputs with 0 < e < 1.
    assert Ergun(**REF) > 0.0


def test_reynolds_form_consistency():
    # Re = rho*vs*dp/mu = 1e3*1e-3*8e-4/1e-3 = 0.8
    # fp = (150 + 1.75*Re/(1-e)) * (1-e)^2 / (e^3 * Re)
    #    = (150 + 1.75*0.8/0.6) * 0.36 / (0.064*0.8)
    #    = 152.3333... * 0.36 / 0.0512 = 54.84 / 0.0512 = 1071.09375
    # dP = fp * rho*vs^2*L / dp = 1071.09375 * 1e3*1e-6 / 8e-4 = 1338.8671875
    Re = REF["rho"] * REF["vs"] * REF["dp"] / REF["mu"]
    assert Re == pytest.approx(0.8, rel=1e-12)
    fp = (150 + 1.75 * Re / (1 - REF["voidage"])) * (1 - REF["voidage"]) ** 2 / (REF["voidage"] ** 3 * Re)
    assert fp == pytest.approx(1071.09375, rel=1e-9)
    dP_from_fp = fp * REF["rho"] * REF["vs"] ** 2 * 1.0 / REF["dp"]
    assert Ergun(**REF) == pytest.approx(dP_from_fp, rel=1e-9)
