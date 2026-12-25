import numpy as np
import pytest

from akkudoktoreos.devices.heatpump import (
    HeatPumpCapacityPoint,
    HeatPumpCOPPoint,
    HeatPumpProfile,
    HeatPumpProvenance,
)
from akkudoktoreos.optimization.request.thermal import max_heat_w


def _capacity(rows):
    return tuple(
        HeatPumpCapacityPoint(
            outdoor_temperature_c=outdoor,
            delivery_temperature_c=delivery,
            thermal_power_w=power,
        )
        for outdoor, delivery, power in rows
    )


def _profile(max_rows, min_rows=()):
    return HeatPumpProfile(
        profile_id="test-pump",
        heat_pump_type="air_to_water",
        cop_points=tuple(
            HeatPumpCOPPoint(
                outdoor_temperature_c=outdoor,
                delivery_temperature_c=delivery,
                cop=3.0,
            )
            for outdoor, delivery, _ in max_rows
        ),
        thermal_max_points=_capacity(max_rows),
        thermal_min_points=_capacity(min_rows),
        provenance=HeatPumpProvenance(source="test-source", quality="user_supplied"),
    )


def test_single_point_map():
    profile = _profile([(7.0, 35.0, 5000.0)])
    # only one sample: max(5000) = 5000 W
    assert max_heat_w(profile) == pytest.approx(5000.0)


def test_largest_across_outdoor_temperatures():
    profile = _profile([(-7.0, 35.0, 4200.0), (2.0, 35.0, 5100.0), (7.0, 35.0, 6300.0)])
    # max(4200, 5100, 6300) = 6300 W
    assert max_heat_w(profile) == pytest.approx(6300.0)


def test_largest_is_not_at_an_end_of_the_map():
    profile = _profile([(-7.0, 35.0, 4000.0), (2.0, 35.0, 8000.0), (7.0, 35.0, 6000.0)])
    # max(4000, 8000, 6000) = 8000 W, at the middle sample
    assert max_heat_w(profile) == pytest.approx(8000.0)


def test_largest_across_delivery_temperature_slices():
    profile = _profile(
        [
            (-7.0, 35.0, 4500.0),
            (7.0, 35.0, 6000.0),
            (-7.0, 55.0, 7200.0),
            (7.0, 55.0, 5800.0),
        ]
    )
    # max(4500, 6000, 7200, 5800) = 7200 W, in the 55 degC slice
    assert max_heat_w(profile) == pytest.approx(7200.0)


def test_point_order_does_not_matter():
    rows = [(-7.0, 35.0, 4100.0), (2.0, 35.0, 9100.0), (7.0, 35.0, 6100.0)]
    # max(4100, 9100, 6100) = 9100 W in either order
    assert max_heat_w(_profile(rows)) == pytest.approx(9100.0)
    assert max_heat_w(_profile(rows[::-1])) == pytest.approx(9100.0)


def test_minimum_modulation_map_does_not_change_size():
    profile = _profile(
        [(-7.0, 35.0, 5000.0), (7.0, 35.0, 7000.0)],
        min_rows=[(-7.0, 35.0, 1500.0), (7.0, 35.0, 2000.0)],
    )
    # largest heat: max(5000, 7000, 1500, 2000) = 7000 W; not a sum such as 7000 + 2000
    assert max_heat_w(profile) == pytest.approx(7000.0)


def test_fractional_power_is_not_rounded():
    profile = _profile([(-7.0, 35.0, 3456.25), (7.0, 35.0, 6789.75)])
    # max(3456.25, 6789.75) = 6789.75 W
    assert max_heat_w(profile) == pytest.approx(6789.75)


def test_large_map():
    outdoor = np.linspace(-20.0, 20.0, 41)
    rows = [(float(t), 35.0, 3000.0 + 100.0 * i) for i, t in enumerate(outdoor)]
    # last index is 40: 3000 + 100 * 40 = 7000 W
    assert max_heat_w(_profile(rows)) == pytest.approx(7000.0)


# NOT SETTLED: whether "performance map" includes operating_points, so should a paired rating with more heat than every thermal_max_points sample set the size?
