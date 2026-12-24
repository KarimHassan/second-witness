import numpy as np
import pytest

from fluids.friction import Avci_Karagoz_2009


def test_documented_case():
    # 0.01*Re*eD = 0.01*1e5*1e-4 = 0.1
    # 1 + 10*sqrt(1e-4) = 1.1
    # log argument = 1 + 0.1*1.1 = 1.11
    # f = 6.4 / (ln(1e5) - ln(1.11))**2.4
    #   = 6.4 / (11.512925 - 0.104360)**2.4
    #   = 6.4 / 11.408565**2.4 ~= 0.018571
    expected = 6.4 / (np.log(1e5) - np.log(1.11)) ** 2.4
    assert Avci_Karagoz_2009(1e5, 1e-4) == pytest.approx(expected, rel=1e-12)


def test_smooth_pipe():
    # eD = 0, so log argument = 1 and ln(1) = 0
    # f = 6.4 / ln(1e5)**2.4 = 6.4 / 11.512925**2.4 ~= 0.01817
    expected = 6.4 / np.log(1e5) ** 2.4
    assert Avci_Karagoz_2009(1e5, 0.0) == pytest.approx(expected, rel=1e-12)


def test_moderate_roughness():
    # 0.01*1e4*0.01 = 1
    # 1 + 10*sqrt(0.01) = 2
    # log argument = 1 + 1*2 = 3
    # f = 6.4 / (ln(1e4) - ln(3))**2.4
    #   = 6.4 / (9.210340 - 1.098612)**2.4
    #   = 6.4 / 8.111728**2.4 ~= 0.0421
    expected = 6.4 / (np.log(1e4) - np.log(3.0)) ** 2.4
    assert Avci_Karagoz_2009(1e4, 0.01) == pytest.approx(expected, rel=1e-12)


def test_high_roughness():
    # 0.01*1e6*0.04 = 400
    # 1 + 10*sqrt(0.04) = 3
    # log argument = 1 + 400*3 = 1201
    # f = 6.4 / (ln(1e6) - ln(1201))**2.4
    #   = 6.4 / (13.815511 - 7.090910)**2.4
    #   = 6.4 / 6.724601**2.4 ~= 0.0660
    expected = 6.4 / (np.log(1e6) - np.log(1201.0)) ** 2.4
    assert Avci_Karagoz_2009(1e6, 0.04) == pytest.approx(expected, rel=1e-12)


def test_low_turbulent_reynolds():
    # 0.01*4000*0.0025 = 0.1
    # 1 + 10*sqrt(0.0025) = 1.5
    # log argument = 1 + 0.1*1.5 = 1.15
    # f = 6.4 / (ln(4000) - ln(1.15))**2.4
    #   = 6.4 / (8.294050 - 0.139762)**2.4
    #   = 6.4 / 8.154288**2.4 ~= 0.0416
    expected = 6.4 / (np.log(4000.0) - np.log(1.15)) ** 2.4
    assert Avci_Karagoz_2009(4000.0, 0.0025) == pytest.approx(expected, rel=1e-12)


def test_very_high_reynolds_rough_pipe():
    # 0.01*1e12*0.01 = 1e8
    # 1 + 10*sqrt(0.01) = 2
    # log argument = 1 + 1e8*2 = 200000001
    # f = 6.4 / (ln(1e12) - ln(200000001))**2.4
    #   ~= 6.4 / ln(5000)**2.4 = 6.4 / 8.517193**2.4 ~= 0.0374
    expected = 6.4 / (np.log(1e12) - np.log(200000001.0)) ** 2.4
    assert Avci_Karagoz_2009(1e12, 0.01) == pytest.approx(expected, rel=1e-12)
