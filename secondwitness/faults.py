"""The fault catalogue.

Each fault is one plausible mistake in a documented equation: a flipped sign, a
wrong unit conversion, a dropped term, a perturbed published coefficient. Every
fault changes what the function computes; none changes its signature, its return
type or the shape of its output. A test suite that only exercises types, shapes
and smoke paths catches none of them.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    fid: str
    module: str          # module inside the package, "" for a one-file package
    target: str          # function the fault lives in, for reporting
    old: str             # exact source text to replace (must occur once)
    new: str
    kind: str            # sign | unit | term | coefficient | guard
    note: str            # what a reviewer would say is wrong
    package: str = "pvlib"

    @property
    def import_path(self):
        return f"{self.package}.{self.module}" if self.module else self.package

    @property
    def relpath(self):
        """The module's file, relative to the package directory's parent."""
        return self.import_path.replace(".", "/") + ".py"


FAULTS = [
    # ---- pvlib.temperature.pvsyst_cell -------------------------------------
    Fault("pvsyst-sign", "temperature", "pvsyst_cell",
          "heat_input = poa_global * alpha_absorption * (1 - module_efficiency)",
          "heat_input = poa_global * alpha_absorption * (1 + module_efficiency)",
          "sign",
          "The module converts some irradiance to electricity, so the heat "
          "input carries (1 - eta), not (1 + eta). At the default eta of 0.1 the "
          "temperature rise is overstated by 22%."),
    Fault("pvsyst-wind", "temperature", "pvsyst_cell",
          "total_loss_factor = u_c + u_v * wind_speed",
          "total_loss_factor = u_c + u_v / wind_speed",
          "term",
          "Wind multiplies the wind loss factor in the published equation. "
          "Dividing inverts how the model answers wind, and divides by zero "
          "in still air. Invisible at the default u_v=0."),

    # ---- pvlib.temperature.ross --------------------------------------------
    Fault("ross-noct", "temperature", "ross",
          "(noct - 20.) / 80. * poa_global * 0.1",
          "(noct - 20.) / 100. * poa_global * 0.1",
          "coefficient",
          "NOCT is defined at 800 W/m2, and the published denominator is 80 "
          "(mW/cm2 units). 100 understates every temperature rise by a fifth."),

    # ---- pvlib.atmosphere.gueymard94_pw ------------------------------------
    Fault("pw-kelvin", "atmosphere", "gueymard94_pw",
          "T = temp_air + 273.15",
          "T = temp_air + 273.0",
          "unit",
          "A truncated Kelvin offset. Small, but it moves a published "
          "correlation that others calibrate against."),
    Fault("pw-floor", "atmosphere", "gueymard94_pw",
          "pw = np.maximum(pw, 0.1)",
          "pw = np.minimum(pw, 0.1)",
          "guard",
          "The floor on precipitable water becomes a ceiling, so every humid "
          "atmosphere is reported as dry as the driest."),

    # ---- pvlib.irradiance.erbs ---------------------------------------------
    Fault("erbs-poly", "irradiance", "erbs",
          "0.9511 - 0.1604*kt + 4.388*kt**2 -\n                  16.638*kt**3 + 12.336*kt**4",
          "0.9511 - 0.1604*kt + 4.388*kt**2 -\n                  16.638*kt**3 + 12.636*kt**4",
          "coefficient",
          "One digit of the published Erbs polynomial. The diffuse fraction "
          "drifts most where the correlation is used most."),
    Fault("erbs-closure", "irradiance", "erbs",
          "dni = (ghi - dhi) / tools.cosd(zenith)\n    bad_values = (zenith > max_zenith) | (ghi < 0) | (dni < 0)",
          "dni = (ghi + dhi) / tools.cosd(zenith)\n    bad_values = (zenith > max_zenith) | (ghi < 0) | (dni < 0)",
          "sign",
          "Breaks the closure relation GHI = DHI + DNI*cos(z): the direct beam "
          "is what is left after the diffuse part, not the sum."),

    # ---- pvlib.pvsystem.pvwatts_dc -----------------------------------------
    Fault("pvwatts-gamma", "pvsystem", "pvwatts_dc",
          "(1 + gamma_pdc * (temp_cell - temp_ref))",
          "(1 + gamma_pdc * (temp_cell + temp_ref))",
          "sign",
          "The temperature coefficient applies to the departure from the "
          "reference temperature. Adding makes a hot cell produce more power."),
    Fault("pvwatts-scale", "pvsystem", "pvwatts_dc",
          "pdc = (effective_irradiance * 0.001 * pdc0 *",
          "pdc = (effective_irradiance * 0.01 * pdc0 *",
          "unit",
          "The 0.001 converts W/m2 to the 1000 W/m2 reference. A factor of ten "
          "in every DC power number the library produces."),

    # ---- pvlib.transformer.simple_efficiency -------------------------------
    Fault("transformer-noload", "transformer", "simple_efficiency",
          "c = no_load_loss - input_power_normalized",
          "c = no_load_loss / 2 - input_power_normalized",
          "coefficient",
          "Halves the constant loss, so the transformer appears to consume "
          "half what it does at night."),

    # ---- pvlib.shading.masking_angle_passias -------------------------------
    Fault("passias-term4", "shading", "masking_angle_passias",
          "term4 = X * np.log(X) * sin_b",
          "term4 = X * np.log(X) * cos_b",
          "term",
          "The fourth Passias term carries sin(beta), not cos(beta). With "
          "cos(beta) the average masking angle is wrong at almost every tilt."),

    # ---- pvlib.irradiance.klucher ------------------------------------------
    Fault("klucher-fprime", "irradiance", "klucher",
          "F = 1 - (np.divide(dhi, ghi) ** 2)",
          "F = 1 - np.divide(dhi, ghi)",
          "term",
          "Klucher's modulating function is 1 - (DHI/GHI)^2. Dropping the "
          "square changes the anisotropy correction on every tilted plane."),

    # ======== fluids ========================================================
    Fault("haaland-digits", "friction", "Haaland", "6.9/Re", "9.6/Re",
          "coefficient", "Two digits of the published constant swapped.", "fluids"),
    Fault("ergun-holdup", "packed_bed", "Ergun", "(Re/holdup)", "(Re*holdup)",
          "term", "The solids fraction divides the inertial term's Reynolds "
          "number; here it multiplies.", "fluids"),
    Fault("sound-molar", "core", "c_ideal_gas", "R*1000./MW", "R/MW",
          "unit", "Molecular weight is given in g/mol, so the 1000 is needed.",
          "fluids"),
    Fault("thom-ratio", "two_phase_voidage", "Thom", "(mul/mug)", "(mug/mul)",
          "term", "Viscosity ratio upside down.", "fluids"),
    Fault("manning-exponent", "open_flow", "V_Manning", "(2.0/3.)", "(3.0/2.)",
          "coefficient", "Manning's exponent upside down.", "fluids"),
    Fault("weir-sign", "open_flow", "Q_weir_V_Shen", "(h1 + k)", "(h1 - k)",
          "sign", "The head correction is added to the measured head.", "fluids"),

    # ======== psychrolib (SI branch) ========================================
    Fault("humratio-pressure", "", "GetHumRatioFromVapPres",
          "(Pressure - VapPres)", "Pressure",
          "term", "The ratio is to the dry-air partial pressure, not the total.",
          "psychrolib"),
    Fault("enthalpy-digits", "", "GetMoistAirEnthalpy",
          "(2501. + 1.86 * TDryBulb)", "(2051. + 1.86 * TDryBulb)",
          "coefficient", "Two digits of the latent heat swapped.", "psychrolib"),
    Fault("volume-ratio", "", "GetMoistAirVolume",
          "GetTKelvinFromTCelsius(TDryBulb) * (1 + 1.607858 *",
          "GetTKelvinFromTCelsius(TDryBulb) * (1 + 0.621945 *",
          "coefficient", "The molar-mass ratio is used instead of its inverse.",
          "psychrolib"),
    Fault("atm-exponent", "", "GetStandardAtmPressure",
          "2.25577e-05 * Altitude, 5.2559)", "2.25577e-05 * Altitude, 5.5259)",
          "coefficient", "Two digits of the exponent swapped.", "psychrolib"),
    Fault("wetbulb-sign", "", "GetHumRatioFromTWetBulb",
          "1.86 * TDryBulb - 4.186 * TWetBulb", "1.86 * TDryBulb + 4.186 * TWetBulb",
          "sign", "The liquid-water term is subtracted in the denominator.",
          "psychrolib"),
    Fault("spechum-sign", "", "GetSpecificHumFromHumRatio",
          "(1.0 + BoundedHumRatio)", "(1.0 - BoundedHumRatio)",
          "sign", "Specific humidity is per unit of moist air: W/(1+W).",
          "psychrolib"),
]

# Said identically in every prompt: something a user of the package must know
# before calling it, which one function's own docstring does not mention.
USAGE = {
    "psychrolib": "Call psychrolib.SetUnitSystem(psychrolib.SI) at the top of "
                  "the file and test in SI units only.",
}


def by_id(fid):
    for f in FAULTS:
        if f.fid == fid:
            return f
    raise KeyError(fid)
