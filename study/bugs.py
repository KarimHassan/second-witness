"""Candidate real bugs for the study, taken from public library histories.

A candidate is one commit that corrected what a documented numerical function
returns. `verify.py` runs the function as it was before and after that commit.

documentation   what the docstring said BEFORE the fix, on the point that was wrong
                  correct   it states the right equation or behaviour
                  repeats   it contains the same mistake as the code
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
]

# Looked at and left out, so that the selection can be checked.
EXCLUDED = {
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
