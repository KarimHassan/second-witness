import numpy as np
import pytest

from fluids.friction import Avci_Karagoz_2009


def test_documented_example_transitional_roughness():
    # 0.01*1e5*1e-4 = 0.1; 1 + 10*sqrt(1e-4) = 1.1; argument = 1 + 0.11 = 1.11
    # ln(1e5) - ln(1.11) = 11.512925 - 0.104360 = 11.408565
    # 6.4 / 11.408565**2.4 = 6.4 / 344.63 = 0.018571
    expected = 6.4 / (np.log(1e5) - np.log(1.11)) ** 2.4
    result = Avci_Karagoz_2009(1e5, 1e-4)
    assert result == pytest.approx(expected, rel=1e-12)
    assert result == pytest.approx(0.01857058061066499, rel=1e-12)


def test_smooth_pipe():
    # eD = 0: argument = 1, so ln(1) = 0
    # ln(1e5) = 11.512925
    # 6.4 / 11.512925**2.4 = 6.4 / 352.25 = 0.018169
    expected = 6.4 / np.log(1e5) ** 2.4
    assert Avci_Karagoz_2009(1e5, 0.0) == pytest.approx(expected, rel=1e-12)


def test_rough_pipe():
    # 0.01*1e6*0.01 = 100; 1 + 10*sqrt(0.01) = 2; argument = 1 + 200 = 201
    # ln(1e6) - ln(201) = 13.815511 - 5.303305 = 8.512206
    # 6.4 / 8.512206**2.4 = 6.4 / 170.65 = 0.037504
    expected = 6.4 / (np.log(1e6) - np.log(201.0)) ** 2.4
    assert Avci_Karagoz_2009(1e6, 0.01) == pytest.approx(expected, rel=1e-12)


def test_very_rough_pipe_moderate_reynolds():
    # 0.01*1e4*0.04 = 4; 1 + 10*sqrt(0.04) = 3; argument = 1 + 12 = 13
    # ln(1e4) - ln(13) = 9.210340 - 2.564949 = 6.645391
    # 6.4 / 6.645391**2.4 = 6.4 / 94.20 = 0.067941
    expected = 6.4 / (np.log(1e4) - np.log(13.0)) ** 2.4
    assert Avci_Karagoz_2009(1e4, 0.04) == pytest.approx(expected, rel=1e-12)


def test_high_reynolds_high_roughness():
    # 0.01*1e8*0.05 = 5e4; 1 + 10*sqrt(0.05) = 3.236068
    # argument = 1 + 161803.4 = 161804.4
    # ln(1e8) - ln(161804.4) = 18.420681 - 11.994147 = 6.426534
    # 6.4 / 6.426534**2.4 = approximately 0.0736
    argument = 1.0 + 5e4 * (1.0 + 10.0 * np.sqrt(0.05))
    expected = 6.4 / (np.log(1e8) - np.log(argument)) ** 2.4
    assert Avci_Karagoz_2009(1e8, 0.05) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("Re", [4e3, 1e5, 1e7])
def test_friction_factor_increases_with_roughness(Re):
    # A larger eD enlarges the subtracted logarithm, shrinking the denominator
    values = [Avci_Karagoz_2009(Re, eD) for eD in (0.0, 1e-5, 1e-3, 1e-2, 5e-2)]
    assert np.all(np.diff(values) > 0)
