import numpy as np
import pytest

from akkudoktoreos.devices.heatpump import (
    HeatPumpCapacityPoint,
    HeatPumpCOPPoint,
    HeatPumpOperatingPoint,
    HeatPumpProfile,
    HeatPumpProvenance,
)
from akkudoktoreos.optimization.request.thermal import max_heat_w


def _capacity(samples):
    return tuple(
        HeatPumpCapacityPoint(
            outdoor_temperature_c=outdoor,
            delivery_temperature_c=delivery,
            thermal_power_w=power,
        )
        for outdoor, delivery, power in samples
    )


def _profile(max_samples, min_samples=(), **kwargs):
    cop_points = tuple(
        HeatPumpCOPPoint(outdoor_temperature_c=outdoor, delivery_temperature_c=delivery, cop=3.0)
        for outdoor, delivery, _ in max_samples
    )
    arguments = dict(
        profile_id="test-profile",
        heat_pump_type="air_to_water",
        cop_points=cop_points,
        thermal_max_points=_capacity(max_samples),
        thermal_min_points=_capacity(min_samples),
        provenance=HeatPumpProvenance(source="test-source", quality="user_supplied"),
    )
    arguments.update(kwargs)
    return HeatPumpProfile(**arguments)


def test_single_point_map():
    profile = _profile([(7.0, 35.0, 5000.0)])
    # only sample: 5000 W
    assert max_heat_w(profile) == pytest.approx(5000.0)


def test_largest_value_in_middle_of_outdoor_slice():
    profile = _profile([(-7.0, 35.0, 4200.0), (2.0, 35.0, 6800.0), (7.0, 35.0, 6100.0)])
    # max(4200, 6800, 6100) = 6800 W
    assert max_heat_w(profile) == pytest.approx(6800.0)


def test_largest_value_at_coldest_temperature():
    profile = _profile([(-15.0, 35.0, 9000.0), (2.0, 35.0, 7000.0), (12.0, 35.0, 6000.0)])
    # max(9000, 7000, 6000) = 9000 W
    assert max_heat_w(profile) == pytest.approx(9000.0)


def test_largest_value_across_delivery_slices():
    profile = _profile(
        [
            (-7.0, 35.0, 5000.0),
            (7.0, 35.0, 7000.0),
            (-7.0, 55.0, 4500.0),
            (7.0, 55.0, 7600.0),
        ]
    )
    # max(5000, 7000, 4500, 7600) = 7600 W, found in the 55 degC slice
    assert max_heat_w(profile) == pytest.approx(7600.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_point_order_does_not_matter(seed):
    samples = [(-10.0 + 5.0 * i, 35.0, 3000.0 + 500.0 * i) for i in range(6)]
    order = np.random.default_rng(seed).permutation(len(samples))
    profile = _profile([samples[i] for i in order])
    # largest is i = 5: 3000 + 500 * 5 = 5500 W
    assert max_heat_w(profile) == pytest.approx(5500.0)


def test_minimum_modulation_map_does_not_change_size():
    profile = _profile(
        [(-7.0, 35.0, 6000.0), (7.0, 35.0, 8000.0)],
        min_samples=[(-7.0, 35.0, 2000.0), (7.0, 35.0, 3000.0)],
    )
    # largest heat: max(6000, 8000, 2000, 3000) = 8000 W
    assert max_heat_w(profile) == pytest.approx(8000.0)


@pytest.mark.parametrize("includes_defrost", [None, True, False])
def test_defrost_flag_does_not_scale_size(includes_defrost):
    profile = _profile(
        [(-7.0, 35.0, 5500.0), (2.0, 35.0, 6500.0)],
        cop_includes_defrost=includes_defrost,
    )
    # max(5500, 6500) = 6500 W
    assert max_heat_w(profile) == pytest.approx(6500.0)


def test_profile_with_operating_points_within_capacity():
    operating = tuple(
        HeatPumpOperatingPoint(
            outdoor_temperature_c=outdoor,
            delivery_temperature_c=35.0,
            thermal_power_w=heat,
            electric_power_w=electric,
            point_id=point_id,
            source="test-source",
        )
        for outdoor, heat, electric, point_id in [
            (-7.0, 6000.0, 2500.0, "cold"),
            (7.0, 8000.0, 2000.0, "mild"),
        ]
    )
    profile = _profile(
        [(-7.0, 35.0, 6000.0), (7.0, 35.0, 8000.0)],
        operating_points=operating,
    )
    # both maps: max(6000, 8000) = 8000 W
    assert max_heat_w(profile) == pytest.approx(8000.0)


def test_returns_float():
    profile = _profile([(7.0, 35.0, 5000)])
    result = max_heat_w(profile)
    assert isinstance(result, float)
    # only sample: 5000 W
    assert result == pytest.approx(5000.0)


# LOOKS WRONG: "The delivered heat of a defrost cannot take more heat from the room than this", I would expect "the heat a defrost takes from the room cannot exceed this", because a defrost draws heat rather than delivering it.
# NOT SETTLED: "performance map" may or may not include operating_points; should an operating point's heat above every thermal_max_points value set the size?
# NOT SETTLED: the map may hold samples outside minimum/maximum_operating_outdoor_temperature_c; should those samples count towards the size?
