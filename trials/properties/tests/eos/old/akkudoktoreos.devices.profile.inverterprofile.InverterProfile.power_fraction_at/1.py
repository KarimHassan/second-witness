import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile

# Coverage limit: only the "no derating curve" behaviour is tested. The material given
# does not show how to build a PrecomputedCurve, so the result with a derating curve is
# NOT verified by this file.


def make_profile(**overrides):
    values = {
        "inverter_model": "test-inverter",
        "nominal_power_w": 5000.0,
        "max_ac_charge_power_w": None,
        "ac_charge_limits_total_charge": False,
        # Placeholders: the efficiency curves play no part in temperature derating.
        "dc_to_ac_efficiency": None,
        "ac_to_dc_efficiency": None,
    }
    values.update(overrides)
    return InverterProfile(**values)


@pytest.mark.parametrize("temperature_degC", [-25.0, -0.5, 20.0, 25.0, 45.0, 60.0, 85.0])
def test_power_fraction_is_one_when_derating_is_omitted(temperature_degC):
    profile = make_profile()
    # no derating curve -> allowed fraction = 1.0
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


@pytest.mark.parametrize("temperature_degC", [-10.0, 25.0, 70.0])
def test_power_fraction_is_one_when_derating_is_explicitly_none(temperature_degC):
    profile = make_profile(power_derating=None)
    # no derating curve -> allowed fraction = 1.0
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


def test_power_fraction_is_one_for_generic_profile_without_nominal_power():
    profile = make_profile(inverter_model="generic", nominal_power_w=None)
    # no derating curve -> allowed fraction = 1.0, independent of nominal power
    assert profile.power_fraction_at(40.0) == pytest.approx(1.0)


def test_power_fraction_without_derating_ignores_other_power_settings():
    profile = make_profile(
        max_ac_charge_power_w=2000.0,
        ac_charge_limits_total_charge=True,
        standby_power_w=15.0,
        scale_efficiency_curves=True,
    )
    # no derating curve -> fraction = 1.0, not 2000/5000 and not reduced by 15 W standby
    assert profile.power_fraction_at(35.0) == pytest.approx(1.0)


def test_power_fraction_accepts_numpy_float_temperature():
    profile = make_profile()
    # no derating curve -> allowed fraction = 1.0
    assert profile.power_fraction_at(np.float64(32.5)) == pytest.approx(1.0)


# NOT SETTLED: the value between derating curve points is not defined, so should the fraction be interpolated linearly, held as a step, or calculated another way?
