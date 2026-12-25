import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile

# Coverage limit: only the documented "without a derating curve" case is tested.
# The outline does not say how to build a PrecomputedCurve, so behaviour WITH a
# derating curve is NOT verified here. A pass is no evidence for that case.


def make_profile(**overrides):
    values = {
        "inverter_model": "test-inverter",
        "nominal_power_w": 5000.0,
        "max_ac_charge_power_w": 3000.0,
        "ac_charge_limits_total_charge": False,
        # The efficiency curves play no part in temperature derating.
        "dc_to_ac_efficiency": object(),
        "ac_to_dc_efficiency": object(),
    }
    values.update(overrides)
    return InverterProfile(**values)


@pytest.mark.parametrize(
    "temperature_degC",
    [-20.0, 0.0, 25.0, 40.0, 60.0],
)
def test_default_derating_gives_full_power(temperature_degC):
    profile = make_profile()
    # No derating curve (default None) -> documented fraction 1.0
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


@pytest.mark.parametrize("temperature_degC", [-10.0, 20.0, 50.0])
def test_explicit_none_derating_gives_full_power(temperature_degC):
    profile = make_profile(power_derating=None)
    # power_derating=None -> documented fraction 1.0
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


def test_generic_profile_without_nominal_power_gives_full_power():
    profile = make_profile(nominal_power_w=None, max_ac_charge_power_w=None)
    # Generic profile, no derating curve -> 1.0
    assert profile.power_fraction_at(25.0) == pytest.approx(1.0)


def test_other_settings_do_not_derate_without_curve():
    profile = make_profile(
        ac_charge_limits_total_charge=True,
        standby_power_w=25.0,
        scale_efficiency_curves=True,
    )
    # These fields are not derating curves, so the fraction stays 1.0
    assert profile.power_fraction_at(45.0) == pytest.approx(1.0)


def test_numpy_temperature_gives_full_power():
    profile = make_profile()
    for temperature_degC in np.linspace(-20.0, 60.0, 9):
        # No derating curve -> 1.0 at every temperature
        assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


# NOT SETTLED: the derating curve's evaluation between its given points is not defined, so should the fraction be linearly interpolated, stepped, or fitted in some other way?
