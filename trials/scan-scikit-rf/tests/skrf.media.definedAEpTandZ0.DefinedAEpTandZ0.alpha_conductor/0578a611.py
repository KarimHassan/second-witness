import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

# Expected values are in Np/m: the documented R = 2 * Z_n * alpha_conductor
# needs nepers, while A is given in dB.
# 1 dB = ln(10)/20 Np = 0.11512925465 Np
DB_TO_NP = np.log(10) / 20


def make_freq():
    # 1, 2, 3, 4 GHz
    return Frequency(1, 4, 4, unit="GHz")


def test_scalar_A_follows_square_root_of_frequency():
    media = DefinedAEpTandZ0(frequency=make_freq(), A=2.0, f_A=1e9)
    # A(f) = 2*sqrt(f/1 GHz) dB/m
    expected = np.array([
        0.2302585093,  # 2*sqrt(1) = 2 dB/m * 0.11512925465
        0.3256347,     # 2*sqrt(2) = 2.828427125 dB/m * 0.11512925465
        0.3988194,     # 2*sqrt(3) = 3.464101615 dB/m * 0.11512925465
        0.4605170186,  # 2*sqrt(4) = 4 dB/m * 0.11512925465
    ])
    np.testing.assert_allclose(media.alpha_conductor, expected, rtol=1e-6)


def test_default_f_A_is_one_hertz():
    freq = Frequency(100, 400, 2, unit="Hz")
    media = DefinedAEpTandZ0(frequency=freq, A=1.0)
    # 1*sqrt(100/1) = 10 dB/m -> 1.1512925465 Np/m
    # 1*sqrt(400/1) = 20 dB/m -> 2.3025850930 Np/m
    expected = np.array([1.1512925465, 2.3025850930])
    np.testing.assert_allclose(media.alpha_conductor, expected, rtol=1e-9)


def test_value_at_f_A_equals_A():
    freq = Frequency(5, 5, 1, unit="GHz")
    media = DefinedAEpTandZ0(frequency=freq, A=8.685889638, f_A=5e9)
    # 8.685889638 dB/m * sqrt(5e9/5e9) * 0.11512925465 = 1 Np/m
    np.testing.assert_allclose(media.alpha_conductor, 1.0, rtol=1e-8)


def test_default_A_gives_no_conductor_loss():
    media = DefinedAEpTandZ0(frequency=make_freq())
    # A = 0 -> 0*sqrt(f/f_A) = 0
    np.testing.assert_allclose(media.alpha_conductor, 0.0, atol=1e-15)


def test_array_A_is_applied_per_frequency():
    A = np.array([1.0, 2.0, 3.0, 4.0])
    media = DefinedAEpTandZ0(frequency=make_freq(), A=A, f_A=1e9)
    expected = np.array([
        1.0,                # 1*sqrt(1) dB/m
        2.0 * np.sqrt(2),   # 2.828427125 dB/m
        3.0 * np.sqrt(3),   # 5.196152423 dB/m
        8.0,                # 4*sqrt(4) dB/m
    ]) * DB_TO_NP
    np.testing.assert_allclose(media.alpha_conductor, expected, rtol=1e-9)


@pytest.mark.parametrize("model", ["frequencyinvariant", "djordjevicsvensson"])
def test_independent_of_dielectric_and_impedance(model):
    media = DefinedAEpTandZ0(
        frequency=make_freq(), A=1.0, f_A=1e9, ep_r=4.3, tanD=0.02,
        z0=75.0, z0_port=50.0, model=model,
    )
    # conductor loss is only A*sqrt(f/f_A), converted to Np/m
    expected = np.sqrt(np.array([1.0, 2.0, 3.0, 4.0])) * DB_TO_NP
    np.testing.assert_allclose(media.alpha_conductor, expected, rtol=1e-9)

# LOOKS WRONG: the examples pass `tand=` and `f_Ep=`, expected `tanD=` and `f_ep=` as in the signature, since the misspelled names may be absorbed by **kwargs and silently ignored.
# LOOKS WRONG: A is given in dB/m/sqrt(Hz) but A(f) = A*sqrt(f/f_A) has a dimensionless ratio, expected A in dB/m (the value at f_A), since the stated unit holds only without that normalization.
# LOOKS WRONG: the Djordjevic-Svensson equation gives epsilon_r(f) using only f_epsilon on the right, expected ln((f_high + j*f)/(f_low + j*f)), since as written it does not vary with f.
# LOOKS WRONG: permittivity is stated as ep' + j*ep'*tanD, expected ep' - j*ep'*tanD, since a passive lossy dielectric has a negative imaginary part under the exp(+j*omega*t) convention used in R + j*omega*L.
# LOOKS WRONG: R = 2*Z_n*alpha_conductor is stated while A is in dB and no conversion is given, expected an explicit alpha[Np/m] = alpha[dB/m]*ln(10)/20, since the RLGC relation holds only in nepers.
