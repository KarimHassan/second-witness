"""Candidate real bugs for the study, taken from public library histories.

A candidate is one commit that corrected what a documented numerical function
returns. `verify.py` runs the function as it was before and after that commit.

documentation   what the docstring said BEFORE the fix, on the point that was wrong
                  correct   it states the right equation or behaviour
                  repeats   it contains the same mistake as the code, in its text or in an
                            example's output
                  mixed     its text is right and an example's output is wrong
                  silent    it does not settle the point
independent     a value worked out without the library, where that is simple.
                It is not a substitute for a reviewer checking the cited source.

None of these has been checked by a scientific reviewer yet.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Bug:
    bid: str
    repo: str
    fix: str              # the commit that corrected it
    path: str
    function: str
    call: str             # evaluated before and after
    documentation: str
    what: str
    prelude: str = ""     # names the function needs, or "module" to run its whole file
    helpers: tuple = ()   # other functions to take from the same file
    independent: str = ""


NP = "import numpy as np, pandas as pd\n"
PINT = ("import numpy as np, pint\nunits = pint.UnitRegistry()\n"
        "atleast_1d = np.atleast_1d\n")
HOURS = "pd.date_range('2020-01-01', periods=%d, freq='h')"

COLOUR = """
import numpy as np
from typing import Any
ArrayLike = NDArrayFloat = Any
as_float_array = lambda x: np.asarray(x, dtype=float)
as_float = to_domain_1 = from_range_1 = np.asarray
tsplit = lambda a: np.array([a[..., i] for i in range(a.shape[-1])])
tstack = lambda a: np.stack(a, axis=-1)
"""
SKRF = "import numpy as np\nnpy = np\nfrom typing import Any\nNumberLike = Any\n"

# The panel faces the part of the sun's direction that is perpendicular to its axis.
TRACKER = """
def tilted_axis_azimuth(zenith, azimuth, tilt, axis):
    z, a, t, x = np.radians([zenith, azimuth, tilt, axis])
    sun = np.array([np.sin(z) * np.sin(a), np.sin(z) * np.cos(a), np.cos(z)])
    along = np.array([np.cos(t) * np.sin(x), np.cos(t) * np.cos(x), -np.sin(t)])
    face = sun - sun.dot(along) * along
    return float(np.degrees(np.arctan2(face[0], face[1])) % 360)
"""

BUGS = [
    Bug("sapm-ixx", "pvlib/pvlib-python", "ec6fd33", "pvlib/pvsystem.py", "sapm",
        "sapm(1000., 50., dict(C0=1., C1=0., C2=0., C3=0., C4=1., C5=0., C6=1., C7=0., "
        "Isco=5., Impo=4., Voco=40., Vmpo=30., Aisc=.001, Aimp=-.001, Bvoco=-.1, "
        "Mbvoc=0., Bvmpo=-.1, Mbvmp=0., N=1., Cells_in_Series=60, IXO=4.9, IXXO=3.))['i_xx']",
        "silent", "The fifth point of the I-V curve used the temperature coefficient of the "
        "short-circuit current instead of the one at maximum power. A comment in the code "
        "argued that the paper had the typo.",
        NP + "from scipy import constants\nfrom collections import OrderedDict\n",
        independent="3. * (1 + -.001 * (50 - 25))"),
    Bug("deltat-1860", "pvlib/pvlib-python", "7b17d62", "pvlib/spa.py", "calculate_deltat",
        "float(calculate_deltat(1880, 6))", "silent",
        "First coefficient of the 1860-1900 polynomial typed as 7.6 instead of 7.62.",
        NP + "import warnings\nnp.asscalar = lambda a: a.item()   # gone from numpy\n"),
    Bug("schlick-180", "pvlib/pvlib-python", "35f601f", "pvlib/iam.py", "schlick_diffuse",
        "[float(schlick_diffuse(180.)[k]) for k in ('sky', 'ground')]", "silent",
        "The closed form is 0/0 for a surface facing straight down, so it returned nan or inf.",
        NP + "cosd = lambda x: np.cos(np.radians(x))\nsind = lambda x: np.sin(np.radians(x))\n",
        ("_schlick_diffuse_sky",)),
    Bug("hsu-pm25", "pvlib/pvlib-python", "37fba6b", "pvlib/soiling.py", "hsu",
        "float(hsu(pd.Series([9.] + 23 * [0.], index=" + HOURS % 24 + "), 1., 0., 5e-5, 5e-5)"
        "[pd.Timestamp('2020-01-01 23:00')])",
        "silent", "The conversion from seconds to an hour multiplied only the coarse "
        "particles. Fine particles deposited 3600 times too slowly.",
        NP + "cosd = lambda x: np.cos(np.radians(x))\n",
        independent="1 - 0.3437 * __import__('math').erf(0.17 * (23 * 3600 * 5e-5 * 0.0009)**0.8473)"),
    Bug("dirint-ends", "pvlib/pvlib-python", "c238c48", "pvlib/irradiance.py",
        "_delta_kt_prime_dirint",
        "_delta_kt_prime_dirint(pd.Series([.2, .4, .7], index=" + HOURS % 3 + "), True, None).tolist()",
        "silent", "The first and last points have one neighbour. Their variability was halved "
        "instead of using that one difference.", NP, independent="[.2, .25, .3]"),
    Bug("pvwatts-ac-zero", "pvlib/pvlib-python", "bb0e0b4", "pvlib/pvsystem.py", "pvwatts_ac",
        "np.asarray(pvwatts_ac(np.array([0., 50.]), 100.)).tolist()", "silent",
        "nan output power when the input power is zero.", NP),
    Bug("papaevangelo-log", "CalebBell/fluids", "5fa218f", "fluids/friction.py",
        "Papaevangelo_2010", "Papaevangelo_2010(1E5, 1E-4)", "repeats",
        "Natural logarithm of the Reynolds number instead of base 10.",
        "from math import *\n",
        independent="(0.2479 - 0.0000947 * (7 - 5)**4) / "
                    "__import__('math').log10(1e-4 / 3.615 + 7.366 / 1e5**0.9142)**2"),
    Bug("api520-limit", "CalebBell/fluids", "b975b7c", "fluids/safety_valve.py", "API520_B",
        "API520_B(2 * atm, 1.5 * atm, 0.21)", "silent",
        "No value was assigned at exactly 50% backpressure, where the documentation contradicts itself.",
        "atm = 101325.0\n", independent="1.0"),
    Bug("popiel-32", "CalebBell/ht", "da342ea", "ht/conv_free_immersed.py",
        "Nu_vertical_cylinder_Popiel_Churchill",
        "Nu_vertical_cylinder_Popiel_Churchill(0.7, 1E10, 2.5, 1)", "repeats",
        "32 squared instead of its square root. Two later review papers print the same mistake; "
        "the original paper is right.",
        "from math import *\n"
        "def Nu_vertical_plate_Churchill(Pr, Gr):\n"
        "    return (0.825 + 0.387*(Pr*Gr)**(1/6.)/(1 + (0.492/Pr)**(9/16.))**(8/27.))**2\n"),
    Bug("dlnpws-ip", "psychrometrics/psychrolib", "05600ec", "src/python/psychrolib.py",
        "dLnPws_", "(SetUnitSystem(IP), dLnPws_(10.))[1]", "correct",
        "Derivative of the vapour-pressure equation over ice, in IP units: a cubic term was "
        "multiplied by 2 instead of 3.", "module",
        independent="(SetUnitSystem(IP), (math.log(GetSatVapPres(10.001)) - math.log(GetSatVapPres(9.999))) / .002)[1]"),
    Bug("tke-sqrt", "Unidata/MetPy", "c3737e3c2", "src/metpy/calc/turbulence.py", "tke",
        "float(tke(np.array([2., -2.]), np.array([1., -1.]), np.array([2., -2.]), True))",
        "repeats", "A square root that does not belong in turbulent kinetic energy.", NP,
        independent="0.5 * (4 + 1 + 4)"),
    Bug("wind-from", "Unidata/MetPy", "556b3285d", "metpy/calc/basic.py", "get_wind_dir",
        "float(get_wind_dir(np.array([1.]) * units('m/s'), np.array([0.]) * units('m/s'))"
        ".to('deg').m[0])", "silent",
        "Gave the direction the wind blows to. By convention it is the direction it comes "
        "from. The documentation did not say which.", PINT, independent="270."),
    Bug("mixing-epsilon", "Unidata/MetPy", "085ead72c", "metpy/calc/basic.py", "mixing_ratio",
        "mixing_ratio(20., 1000.)", "correct",
        "Returned the ratio of pressures. The documentation promises the ratio of masses, "
        "which needs the ratio of molar masses.", "epsilon = 18.01528 / 28.9644\n",
        independent="18.01528 / 28.9644 * 20 / 980"),
    Bug("heat-index-dry", "Unidata/MetPy", "bebfa1963", "src/metpy/calc/basic.py", "heat_index",
        "float(heat_index(np.array([100.]) * units.degF, np.array([.05]), mask_undefined=False)"
        ".to('degF').m[0])", "silent",
        "The correction for dry air was applied with the wrong units.",
        PINT.replace("UnitRegistry()", "UnitRegistry(autoconvert_offset_to_baseunit=True)")
        + "units.define('percent = 0.01 = %')\nfrom numpy.ma import masked_array\n"),
    Bug("tracker-azimuth", "pvlib/pvlib-python", "7254a7f", "pvlib/tracking.py", "singleaxis",
        "float(singleaxis(pd.Series([60.], index=" + HOURS % 1 + "), pd.Series([100.], "
        "index=" + HOURS % 1 + "), axis_tilt=20, axis_azimuth=160, backtrack=False)"
        "['surface_azimuth'].iloc[0])", "correct",
        "The panel's compass direction was reflected about the tracker axis.",
        NP + "import logging\npvl_logger = logging.getLogger('x')\n"
        "import types\n# a removed pandas module, used only to compare the two indexes\n"
        "pd.util.testing = types.SimpleNamespace(assert_index_equal=lambda *a, **k: None)\n"
        "cosd = lambda x: np.cos(np.radians(x))\nsind = lambda x: np.sin(np.radians(x))\n" + TRACKER,
        independent="tilted_axis_azimuth(60., 100., 20., 160.)"),
    Bug("pupil-log", "colour-science/colour", "fd8a562b", "colour/contrast/barten1999.py",
        "pupil_diameter_Barten1999", "float(pupil_diameter_Barten1999(100., 60., 60.))",
        "repeats", "Natural logarithm instead of base 10 in the pupil-size formula.", COLOUR,
        independent="5 - 3 * np.tanh(0.4 * np.log10(100 * 60 * 60 / 1600))"),
    Bug("air-co2-ppm", "colour-science/colour", "68342cb8", "colour/phenomena/rayleigh.py",
        "F_air_Bodhaine1999", "float(F_air_Bodhaine1999(0.555, 360.))", "repeats",
        "CO2 in parts per million was used in a formula that needs percent.",
        COLOUR + "CONSTANT_STANDARD_CO2_CONCENTRATION = 300\n",
        ("N2_depolarisation", "O2_depolarisation")),
    Bug("hsl-saturation", "colour-science/colour", "e5133495", "colour/models/rgb/cylindrical.py",
        "HSL_to_RGB", "HSL_to_RGB(np.array([0., 1., .5])).tolist()", "silent",
        "The rule for grey was applied at full saturation, so pure red came out grey.", COLOUR,
        independent="list(__import__('colorsys').hls_to_rgb(0., .5, 1.))"),
    Bug("gaussian-fwhm", "colour-science/colour", "708ded0d", "colour/colorimetry/generation.py",
        "sd_gaussian_fwhm", "sd_gaussian_fwhm(555, 20, Shape())[1]", "mixed",
        "The curve was not at half its height at half its stated width.",
        COLOUR + "SpectralShape = SpectralDistribution = object\nSPECTRAL_SHAPE_DEFAULT = None\n"
        "class Shape:\n    wavelengths = np.array([555., 565.])\n"
        "SpectralDistribution = lambda values, *a, **k: values.tolist()\n", independent=".5"),
    Bug("ellipsoid-equator", "poliastro/poliastro", "8968371",
        "src/poliastro/core/spheroid_location.py", "cartesian_to_ellipsoidal",
        "[float(x) for x in cartesian_to_ellipsoidal(6378., 6357., 0., 6478., 0.)]", "silent",
        "Height above the equator used only one of the two horizontal coordinates.", NP,
        independent="[0., np.pi / 2, 100.]"),
    Bug("hub-pressure", "wind-python/windpowerlib", "fb4430d", "windpowerlib/density.py",
        "rho_ideal_gas", "float(rho_ideal_gas(pd.DataFrame({'pressure': [101325.]}), "
        "{'pressure': 0.}, 80., 288.15).iloc[0])", "correct",
        "Pressure stayed in hPa in a formula that needs Pa, so air was 100 times too thin.", NP,
        independent="(101325. - 80 / 8 * 100) / (287.058 * 288.15)"),
    Bug("power-coefficient", "wind-python/windpowerlib", "5b9e936", "windpowerlib/power_output.py",
        "power_coefficient_curve", "float(power_coefficient_curve(np.array([5.]), "
        "np.array([4., 6.]), np.array([.4, .4]), 80., np.array([1.225]))[0])", "correct",
        "Power was interpolated between table points instead of the power coefficient.", NP,
        ("power_curve", "power_curve_density_correction"),
        independent="1.225 / 8 * 80**2 * np.pi * 5**3 * .4"),
    Bug("relative-air-speed", "CenterForTheBuiltEnvironment/pythermalcomfort", "0a179bc",
        "src/pythermalcomfort/psychrometrics.py", "v_relative", "v_relative(.2, 2.)", "silent",
        "Air speed caused by moving replaced the room's own air speed instead of adding to it.",
        "import math\n", independent=".2 + .3 * (2 - 1)"),
    Bug("en-lower-limits", "CenterForTheBuiltEnvironment/pythermalcomfort", "432528b",
        "src/pythermalcomfort/models.py", "adaptive_en",
        "adaptive_en(25., 25., 20., .1)['tmp_cmf_cat_i_low']", "silent",
        "The lower comfort limits were one degree too high.",
        "def to_calc(ta, tr, v):\n    return (ta + tr) / 2\n"),
    Bug("known-sign-root", "scikit-rf/scikit-rf", "d88126a4", "skrf/mathFunctions.py",
        "sqrt_known_sign", "abs(sqrt_known_sign(np.array([3 - 4j]), np.array([-2 + 1j]))[0]**2 "
        "- (3 - 4j))", "correct",
        "Returned the conjugate of the root, which is not a root.", SKRF, independent="0."),
    Bug("exp-gaussian", "lmfit/lmfit-py", "89dd562", "lmfit/lineshapes.py", "expgaussian",
        "float(expgaussian(1., 1., 0., 2., .5))", "correct",
        "A division by the width was missing inside the error function.",
        "from numpy import exp, sqrt\nfrom scipy.special import erfc\ns2 = sqrt(2.0)\n",
        independent="float(__import__('scipy.stats').stats.exponnorm.pdf(1., 1., 0., 2.))"),
    Bug("ammonia-triple", "jjgomera/iapws", "72a9e1b", "iapws/ammonia.py", "Ttr", "Ttr(.3)",
        "silent", "An exponent was 3 where the published equation has 7."),
    Bug("supercooled-gibbs", "jjgomera/iapws", "a323c9b", "iapws/_iapws.py", "_Supercooled",
        "_Supercooled(273.15, .101325)['g']", "silent",
        "The Gibbs energy was returned without its scale factor.",
        "from math import exp, log\nfrom scipy.optimize import newton\n"),
    Bug("shape-of-peak", "scikit-image/scikit-image", "2dc7c192a",
        "src/_skimage2/feature/corner.py", "shape_index",
        "float(shape_index(None)[0])", "mixed",
        "A round peak was labelled as a pit.",
        NP + "hessian_matrix = lambda *a, **k: None\n"
        "hessian_matrix_eigvals = lambda H: np.array([[-4.], [-4.]])\n", independent="1."),
    Bug("rms-spectrum", "librosa/librosa", "3ae385e", "librosa/feature/spectral.py", "rms",
        "float(rms(S=np.ones((5, 1)))[0, 0])", "correct",
        "Loudness from a spectrum was not divided by the frame length.",
        NP + "_spectrogram = lambda y, S, n_fft, hop_length: (S, n_fft)\n",
        independent="np.sqrt(np.mean(np.eye(8)[0]**2))"),
    Bug("octave-reference", "python-acoustics/python-acoustics", "aa24759",
        "acoustics/signal.py", "fractional_octaves", "float(fractional_octaves(4e-4, 1)[1])",
        "silent", "Sound level was given without dividing by the reference pressure.",
        NP + "REFERENCE_PRESSURE = 2e-5\nOctaveBand = lambda **k: None\n"
        "EqualBand = lambda f: None\npower_spectrum = lambda p, fs: (None, p)\n"
        "integrate_bands = lambda p, a, b: p\n", independent="60."),
]

# Looked at and left out, so that the selection can be checked.
EXCLUDED = {
    "pyet 09772a8 (sunshine hours)": "the fix also changed which arguments are required",
    "scikit-rf abd78d44 (coaxial conductance)": "the fixed version looks wrong too: 2 pi twice",
    "colour ffa6f013 (sCAM Q)": "the paper gives two formulas; its author had to settle it",
    "colour 07172512 (CIE 1994)": "rounding noise under a square root",
    "PlasmaPy 686d514, f5d4b51 (gyroradius, Debye number)": "only the documentation was wrong",
    "PlasmaPy fa967f1 (Spitzer), pythermalcomfort dca7d94, 659d8da, 4185700, thermo 477cca9, "
    "chemicals 2f13f0b, poliastro 2c4e74c, colour 5d1e2c7f": "real, but not yet run on their own",
    "pvlib 7274e0a (Klucher)": "only the documentation was wrong",
    "pvlib 2eaea2c (dEgdT)": "only the documented unit was wrong",
    "pvlib 8fe6a43 (clear-sky slope)": "a private step inside a detector; signature changed",
    "pvlib ceaf104 (golden section)": "a stopping rule in a numerical search, not an equation",
    "fluids 38de03d, ht 03c68cc (Martin plates)": "the fix changed what the argument means",
    "MetPy 7470c4b (geopotential)": "a rounding improvement, not a wrong result",
    "MetPy 16bea9d (thickness)": "a more accurate integration rule, not a wrong one",
    "MetPy f273d73 (SWEAT), 65dd3c0 (Showalter)": "not yet run on their own",
    "thermo 80acf65 (TRC entropy)": "same value before and after; no documentation",
}
