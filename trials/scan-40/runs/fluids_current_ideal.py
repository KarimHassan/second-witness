import numpy as np
import pytest

from fluids.pump import current_ideal


def test_documented_single_phase_example():
    # I = P/(V*PF) = 10000/(120*1) = 83.333333...
    assert current_ideal(V=120, P=1e4, PF=1, phase=1) == pytest.approx(10000 / 120, rel=1e-12)


def test_single_phase_with_power_factor():
    # I = 1500/(230*0.9) = 1500/207 = 7.246377...
    assert current_ideal(P=1500, V=230, phase=1, PF=0.9) == pytest.approx(1500 / 207, rel=1e-12)


def test_single_phase_default_power_factor_is_unity():
    # I = 2400/(240*1) = 10
    assert current_ideal(P=2400, V=240, phase=1) == pytest.approx(10.0, rel=1e-12)


def test_three_phase_unity_power_factor():
    # I = 10000/(208*1*sqrt(3)) = 10000/360.2666 = 27.7572...
    expected = 10000 / (208 * np.sqrt(3))
    assert current_ideal(P=1e4, V=208, phase=3, PF=1) == pytest.approx(expected, rel=1e-12)


def test_three_phase_with_power_factor():
    # I = 10000/(480*0.8*sqrt(3)) = 10000/665.1075 = 15.0352...
    expected = 10000 / (480 * 0.8 * np.sqrt(3))
    assert current_ideal(P=1e4, V=480, phase=3, PF=0.8) == pytest.approx(expected, rel=1e-12)


def test_default_is_three_phase_and_unity_power_factor():
    # I = 5000/(400*1*sqrt(3)) = 5000/692.8203 = 7.21688...
    expected = 5000 / (400 * np.sqrt(3))
    assert current_ideal(P=5000, V=400) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("phase", [1, 3])
def test_zero_power_draws_zero_current(phase):
    # I = 0/(V*PF*k) = 0
    assert current_ideal(P=0, V=230, phase=phase, PF=0.85) == 0


def test_single_to_three_phase_ratio_is_root_three():
    # [P/(V*PF)] / [P/(V*PF*sqrt(3))] = sqrt(3) = 1.7320508...
    single = current_ideal(P=7500, V=415, phase=1, PF=0.75)
    three = current_ideal(P=7500, V=415, phase=3, PF=0.75)
    assert single / three == pytest.approx(np.sqrt(3), rel=1e-12)


# NOT SETTLED: The documentation does not say whether `V` for three-phase is line-to-line or line-to-neutral; the sqrt(3) formula implies line-to-line (for line-to-neutral I would expect P/(3*V*PF)), so should the docstring state line-to-line?
# NOT SETTLED: "Power of the motor" may mean electrical input power or nameplate shaft output; the equation applies to electrical real input power (shaft output would also need division by efficiency), so which should a caller pass as `P`?
