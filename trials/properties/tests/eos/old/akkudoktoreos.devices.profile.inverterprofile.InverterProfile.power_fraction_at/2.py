import numpy as np
import pytest

from akkudoktoreos.devices.profile.inverterprofile import InverterProfile

# Coverage limit: only the "no derating curve" case is tested. The outline does not
# say how a PrecomputedCurve is built or evaluated, so these tests do not show that
# power_fraction_at is correct when power_derating is set.


def make_profile(**overrides):
    # The efficiency curves are placeholders: a temperature derating lookup
    # has no documented dependence on them.
    arguments = {
        "inverter_model": "test-inverter",
        "nominal_power_w": 5000.0,
        "max_ac_charge_power_w": None,
        "ac_charge_limits_total_charge": False,
        "dc_to_ac_efficiency": None,
        "ac_to_dc_efficiency": None,
    }
    arguments.update(overrides)
    return InverterProfile(**arguments)


@pytest.mark.parametrize("temperature_degC", [-40.0, -10.0, 0.0, 25.0, 45.0, 60.0, 100.0])
def test_default_derating_allows_full_power(temperature_degC):
    profile = make_profile()

    # No derating curve -> documented fraction is 1.0
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


def test_explicit_none_derating_allows_full_power():
    profile = make_profile(power_derating=None)

    # power_derating is None -> 1.0
    assert profile.power_fraction_at(35.0) == pytest.approx(1.0)


def test_generic_profile_without_nominal_power_returns_full_fraction():
    profile = make_profile(inverter_model="generic", nominal_power_w=None)

    # A fraction, and no derating curve -> 1.0, even without a nominal power
    assert profile.power_fraction_at(25.0) == pytest.approx(1.0)


@pytest.mark.parametrize("nominal_power_w", [800.0, 5000.0, 30000.0])
def test_result_is_a_fraction_not_a_power_in_watts(nominal_power_w):
    profile = make_profile(nominal_power_w=nominal_power_w)

    # Allowed fraction of nominal power without derating = 1.0, not nominal_power_w
    assert profile.power_fraction_at(25.0) == pytest.approx(1.0)


def test_other_power_settings_do_not_reduce_fraction_without_derating():
    profile = make_profile(
        max_ac_charge_power_w=2500.0,
        ac_charge_limits_total_charge=True,
        standby_power_w=20.0,
        scale_efficiency_curves=True,
    )

    # No derating curve -> 1.0; charge limit and standby power are not derating
    assert profile.power_fraction_at(40.0) == pytest.approx(1.0)


@pytest.mark.parametrize("temperature_degC", [25, np.float32(25.0), np.float64(25.0)])
def test_numeric_temperature_types_allow_full_power_without_derating(temperature_degC):
    profile = make_profile()

    # No derating curve -> 1.0 for int and NumPy scalar temperatures
    assert profile.power_fraction_at(temperature_degC) == pytest.approx(1.0)


# NOT SETTLED: the derating curve's construction and evaluation are not described, so how should the fraction be computed between and beyond its temperature points?
