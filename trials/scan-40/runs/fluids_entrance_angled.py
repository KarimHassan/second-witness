import numpy as np
import pytest

from fluids.fittings import entrance_angled


@pytest.mark.parametrize(
    "angle, expected",
    [
        # cos20=0.9396926208; 0.57 + 0.2819077862 + 0.20*0.8830222216 = 1.0285122305
        (20.0, 1.0285122305),
        # cos30=0.8660254038; 0.57 + 0.2598076211 + 0.20*0.75 = 0.9798076211
        (30.0, 0.9798076211),
        # cos45=0.7071067812; 0.57 + 0.2121320344 + 0.20*0.5 = 0.8821320344
        (45.0, 0.8821320344),
        # cos60=0.5; 0.57 + 0.15 + 0.20*0.25 = 0.77
        (60.0, 0.77),
        # cos75=0.2588190451; 0.57 + 0.0776457135 + 0.20*0.0669872981 = 0.6610431731
        (75.0, 0.6610431731),
        # cos90=0; 0.57 + 0 + 0 = 0.57
        (90.0, 0.57),
    ],
)
def test_documented_equation_values(angle, expected):
    assert entrance_angled(angle) == pytest.approx(expected, rel=1e-9)


def test_docstring_example():
    # 0.57 + 0.30*0.8660254038 + 0.20*0.75 = 0.9798076211
    assert entrance_angled(30) == pytest.approx(0.9798076211353315, rel=1e-12)


def test_explicit_idelchik_method_matches_default():
    # 0.57 + 0.30*0.5 + 0.20*0.25 = 0.77
    assert entrance_angled(60.0, method="Idelchik") == pytest.approx(0.77, rel=1e-12)
    assert entrance_angled(60.0) == pytest.approx(0.77, rel=1e-12)


@pytest.mark.parametrize("angle", [20.0, 30.0, 45.0, 60.0, 90.0])
def test_upward_and_downward_inclination_are_equal(angle):
    # cos(-theta) = cos(theta), so both directions give the same K
    assert entrance_angled(-angle) == pytest.approx(entrance_angled(angle), rel=1e-12)


def test_loss_decreases_as_entrance_approaches_straight():
    # both cosine terms decrease monotonically from 20 to 90 degrees
    values = np.array([entrance_angled(float(a)) for a in np.linspace(20.0, 90.0, 71)])
    assert np.all(np.diff(values) < 0)


# NOT SETTLED: The documented constant 0.57 appears to be Rennels and Hudson's, while the Idelchik formula named by `method` is, as I recall it, 0.5 + 0.3cos(theta) + 0.2cos^2(theta); should 'Idelchik' use 0.5 (K=0.50 rather than 0.57 at 90 degrees), or should the 0.57 be attributed to Rennels? The value tests here follow the documented 0.57.
# NOT SETTLED: For angles from 90 to 180 degrees the equation gives K below the straight-entrance value (0.460 at 150 degrees); should these be rejected, or mirrored to 180 - angle (0.980 at 150 degrees, which I would expect by geometry)?
# NOT SETTLED: Below 20 degrees the method is called unreliable but no behavior is stated; should the function return the equation's value (1.07 at 0 degrees), warn, raise, or clamp?
