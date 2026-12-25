# Scope: these tests cover only the documented "1.0 without a derating curve" case.
# The behaviour WITH a derating curve is NOT tested, because the outline does not say
# how to construct a PrecomputedCurve. A pass is no evidence that derating is correct.

import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile


def make_profile(**overrides):
    # power_fraction_at is about temperature derating only, so the efficiency
    # curves it does not concern are opaque placeholders.
    arguments = {
        "inverter_model": "test-inverter",
        "nominal_power_w": 5000.0,
        "max_ac_charge_power_w": None,
        "ac_charge_limits_total_charge": False,
        "dc_to_ac_efficiency": object(),
        "ac_to_dc_efficiency": object(),
    }
    arguments.update(overrides)
    return InverterProfile(**arguments)


@pytest.mark.parametrize("temperature_degC", [-40.0, -10.0, 0.0, 25.0, 40.0, 60.0, 100.0])
def test_default_profile_without_derating_returns_full_power(temperature_degC):
    profile = make_profile()

    # No derating curve -> documented value 1.0 at any temperature.
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


@pytest.mark.parametrize("temperature_degC", [-10.0, 25.0, 60.0])
def test_explicit_none_derating_returns_full_power(temperature_degC):
    profile = make_profile(power_derating=None)

    # power_derating=None means without derating -> 1.0.
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


@pytest.mark.parametrize("nominal_power_w", [None, 800.0, 5000.0, 30000.0])
def test_no_derating_fraction_does_not_depend_on_nominal_power(nominal_power_w):
    profile = make_profile(nominal_power_w=nominal_power_w)

    # The result is a fraction, not watts: 1.0, including for a generic profile.
    assert profile.power_fraction_at(45.0) == pytest.approx(1.0)


def test_no_derating_fraction_unaffected_by_other_settings():
    profile = make_profile(
        max_ac_charge_power_w=2500.0,
        ac_charge_limits_total_charge=True,
        standby_power_w=25.0,
        scale_efficiency_curves=True,
    )

    # None of these is a derating curve -> 1.0.
    assert profile.power_fraction_at(45.0) == pytest.approx(1.0)


def test_no_derating_accepts_numpy_temperature():
    profile = make_profile()

    # A numpy scalar is an ordinary temperature value -> 1.0.
    assert profile.power_fraction_at(np.float64(35.5)) == pytest.approx(1.0)


# NOT SETTLED: the documentation does not say how the derating curve is read between or beyond its points; should the fraction be interpolated, stepped, held at the end values or extrapolated?
