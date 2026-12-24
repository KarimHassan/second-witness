import numpy as np
import pandas as pd
import pytest

from pyet.radiation import fao_24

# Expected values follow the documented equation literally:
#   PE = (-0.3*D + Rs*(1-albedo)*w) / (lambda*(D + gamma))
# At tmean = 20 degC (FAO-56 definitions):
#   es = 0.6108*exp(17.27*20/257.3) = 2.338282 kPa
#   D = 4098*es/257.3**2 = 0.144740 kPa/degC
#   lambda = 2.501 - 0.002361*20 = 2.45378 MJ/kg
#   gamma = 0.000665*101.3 = 0.0673645 kPa/degC
#   lambda*(D + gamma) = 0.520458
# REL also admits the common constant lambda = 2.45.
REL = 5e-3


def series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(rh=50.0, wind=2.0, rs=20.0, **kwargs):
    kwargs.setdefault("pressure", series([101.3]))
    return fao_24(series([20.0]), series([wind]), series([rs]), series([rh]), **kwargs)


def test_documented_equation_moderate_humidity():
    # w = 1.066 - 0.065 + 0.09 - 0.02 - 0.7875 - 0.0022 = 0.2813
    # PE = (-0.043422 + 20*0.77*0.2813)/0.520458 = 8.24004
    result = run()
    assert result.iloc[0] == pytest.approx(8.24004, rel=REL)


def test_documented_equation_dry_air():
    # w = 1.066 - 0.039 + 0.045 - 0.006 - 0.2835 - 0.0011 = 0.7814
    # PE = (-0.043422 + 15*0.77*0.7814)/0.520458 = 17.25739
    result = run(rh=30.0, wind=1.0, rs=15.0)
    assert result.iloc[0] == pytest.approx(17.25739, rel=REL)


def test_albedo_argument_is_applied():
    # PE = (-0.043422 + 20*1.0*0.2813)/0.520458 = 10.72628
    result = run(albedo=0.0)
    assert result.iloc[0] == pytest.approx(10.72628, rel=REL)


def test_pressure_from_elevation():
    # P = 101.3*((293 - 0.0065*1000)/293)**5.26 = 90.0249 kPa
    # gamma = 0.000665*P = 0.059867
    # PE = 4.288598/(2.45378*(0.144740 + 0.059867)) = 8.54200
    result = run(pressure=None, elevation=1000.0)
    assert result.iloc[0] == pytest.approx(8.54200, rel=REL)


def test_negative_value_is_clipped_by_default():
    # rs = 0: PE = -0.043422/0.520458 = -0.08343, clipped to 0
    result = run(rs=0.0)
    assert result.iloc[0] == 0.0


def test_negative_value_is_kept_without_clipping():
    # rs = 0: PE = -0.3*0.144740/0.520458 = -0.083430
    result = run(rs=0.0, clip_zero=False)
    assert result.iloc[0] == pytest.approx(-0.083430, rel=REL)


def test_series_is_evaluated_elementwise_and_keeps_index():
    tmean = series([20.0, 20.0, 20.0])
    wind = series([2.0, 1.0, 2.0])
    rs = series([20.0, 15.0, 0.0])
    rh = series([50.0, 30.0, 50.0])
    pressure = series([101.3, 101.3, 101.3])

    result = fao_24(tmean, wind, rs, rh, pressure=pressure)

    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # Values as derived above; the third is negative and clipped.
    np.testing.assert_allclose(result.to_numpy(), [8.24004, 17.25739, 0.0], rtol=REL)


# LOOKS WRONG: PE = (-0.3*D + Rs*(1-a)*w)/(lambda*(D+gamma)), I would expect PE = -0.3 + D/(D+gamma)*w*Rs/lambda, because FAO-24 weights the radiation term by D and its -0.3 mm/d offset is not divided by lambda (the tests above follow the text as written).
# LOOKS WRONG: -3.15*(rh/100)**2 in w, I would expect -0.315*(rh/100)**2, because the FAO-24 term is -0.315e-4*RH**2 with RH in percent.
# LOOKS WRONG: -0.0011*u_2 in w, I would expect -0.0011*u_2**2, because the FAO-24 polynomial is quadratic in wind speed and already has a linear term, 0.045*u_2.
# LOOKS WRONG: Rs is multiplied by (1-albedo) with albedo=0.23, I would expect incoming Rs alone, because the FAO-24 radiation coefficients were calibrated on solar radiation, not net shortwave radiation.
# LOOKS WRONG: wind is described as "mean day wind speed", I would expect mean daytime wind speed at 2 m, because FAO-24 defines the wind term of this correction using daytime wind.
# NOT SETTLED: the latent heat of vaporization is not defined, so should lambda be the constant 2.45 MJ/kg or vary with tmean?
