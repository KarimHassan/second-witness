"""Write the form that scientific reviewers fill in.

    python study/review.py CLONES study/review-form.docx

Needs python-docx as well as what verify.py needs. The form leaves out the labels
in bugs.py, because reviewers have to make their own.
"""

import ast
import difflib
import subprocess
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Pt, RGBColor

from bugs import BUGS
from verify import source, value

NONE = "The function names no source. Please choose a standard one and cite it."

# field: {bug: (what the library says was wrong, input, source the function names)}
FIELDS = {
    "Solar energy": {
        "sapm-ixx": (
            "The fifth point of the current-voltage curve, Ixx, used the temperature coefficient of "
            "the short-circuit current. The fix uses the one at maximum power.",
            "Ixx at irradiance 1000 W/m², cell 50 °C, IXXO = 3 A, C6 = 1, C7 = 0, "
            "Aisc = 0.001 /°C, Aimp = -0.001 /°C, reference 25 °C",
            "King, D. et al. (2004), Sandia Photovoltaic Array Performance Model, SAND 2004-3535"),
        "schlick-180": (
            "The formula for diffuse light is 0/0 for a surface facing straight down. The fix gives "
            "the limit instead.",
            "surface tilt 180°; results are [sky, ground]",
            "Xie, Y. et al. (2022), Renewable and Sustainable Energy Reviews 161, 112362, "
            "doi:10.1016/j.rser.2022.112362"),
        "hsu-pm25": (
            "The conversion from seconds to an hour multiplied only the coarse particles. The fix "
            "applies it to the fine particles too.",
            "soiling ratio after 24 hourly steps with rain only in the first; tilt 0°, PM2.5 and "
            "PM10 both 5e-5 g/m³, default deposition velocities 0.0009 and 0.004 m/s",
            "Coello, M. and Boyle, L., Simple Model for Predicting Time Series Soiling of "
            "Photovoltaic Panels, IEEE J. Photovoltaics, doi:10.1109/JPHOTOV.2019.2919628"),
        "dirint-ends": (
            "The first and last values in a series have one neighbour. The old code halved their "
            "variability. The fix uses the one difference as it is.",
            "clearness index kt' = 0.2, 0.4, 0.7 at three successive hours",
            "Perez, R. et al. (1992), Dynamic Global-to-Direct Irradiance Conversion Models, "
            "ASHRAE Transactions, pp. 354-369, equations 2 and 3"),
        "pvwatts-ac-zero": (
            "The efficiency equation divides by the input power, so zero input gave no number. "
            "The fix returns zero.",
            "DC power 0 and 50, nameplate rating 100, default efficiencies 0.96 and 0.9637",
            "Dobos, A. P. (2014), PVWatts Version 5 Manual, NREL"),
        "tracker-azimuth": (
            "The compass direction the panel faces was reflected about the tracker axis.",
            "sun zenith 60°, sun azimuth 100°, axis tilt 20°, axis azimuth 160°, no backtracking; "
            "result is the panel's azimuth in degrees",
            "Lorenzo, E. et al. (2011), Tracking and back-tracking, Progress in Photovoltaics 19, "
            "747-753"),
    },
    "Astronomy and geodesy": {
        "deltat-1860": (
            "The first coefficient of the 1860-1900 polynomial for Delta T was 7.6. The fix makes "
            "it 7.62.",
            "June 1880; result in seconds",
            "NASA, Polynomial Expressions for Delta T, "
            "http://eclipse.gsfc.nasa.gov/SEcat5/deltatpoly.html"),
        "ellipsoid-equator": (
            "For a point on the equator, the height used only the x coordinate. The fix uses "
            "the distance from the axis, sqrt(x² + y²).",
            "semi-axes 6378 and 6357 km, point (0, 6478, 0) km; results are latitude and "
            "longitude in radians and height in km",
            "Bowring, B. R. (1976), Transformation from spatial to geographical coordinates. The "
            "fix also cites Burtch, R., A Comparison of Methods Used in Rectangular to Geodetic "
            "Coordinate Transformations, pp. 2 and 9"),
    },
    "Fluid flow and heat transfer": {
        "papaevangelo-log": (
            "The numerator used the natural logarithm of the Reynolds number. The fix uses base 10.",
            "Re = 1e5, relative roughness 1e-4; result is the Darcy friction factor",
            "Papaevangelou, G. et al. (2010), A New Explicit Relation for the Friction Factor "
            "Coefficient in the Darcy-Weisbach Equation; repeated in Winning and Coole (2013), "
            "doi:10.1007/s10494-012-9419-7"),
        "api520-limit": (
            "At exactly 50% backpressure no value was assigned. The fix assigns one.",
            "set pressure 2 atm and backpressure 1.5 atm, both absolute, which is 50% as gauge "
            "pressures; overpressure 0.21; result is the correction factor Kb",
            "API Standard 520, Part 1, Sizing and Selection"),
        "popiel-32": (
            "The number 32 was squared. The fix takes its square root.",
            "Pr = 0.7, Gr = 1e10, height 2.5 m, diameter 1 m; result is the Nusselt number, using "
            "the Churchill-Chu correlation for a vertical plate",
            "Popiel, C. O., Wojtkowiak, J. and Bober, K. (2007), Experimental Thermal and Fluid "
            "Science 32, 607-613, doi:10.1016/j.expthermflusci.2007.07.003"),
    },
    "Weather and humid air": {
        "dlnpws-ip": (
            "In the derivative of the vapour-pressure equation over ice, the cubic term was "
            "multiplied by 2. The fix multiplies it by 3.",
            "10 °F; result is d ln(Pws)/dT per °F",
            "ASHRAE Handbook - Fundamentals (2017), chapter 1, equations 5 and 6"),
        "tke-sqrt": (
            "Turbulent kinetic energy was returned with a square root. The fix removes it.",
            "departures from the mean u = (2, -2), v = (1, -1), w = (2, -2) m/s", NONE),
        "wind-from": (
            "The function gave the direction the wind blows towards. The fix gives the direction "
            "it comes from.",
            "u = 1 m/s towards the east, v = 0; result in degrees", NONE),
        "mixing-epsilon": (
            "The result was the ratio of pressures. The fix multiplies by the ratio of molar masses.",
            "water vapour, partial pressure 20, total pressure 1000", NONE),
        "heat-index-dry": (
            "The correction for dry air was applied with the wrong units, and the function "
            "stopped with an error.",
            "100 °F, relative humidity 5%; result in °F",
            "Rothfusz (1990), a regression of Steadman (1979). The function gives only these "
            "short names in its documentation"),
    },
    "Water and mixtures": {
        "ammonia-triple": (
            "One term had x to the power 3. The fix makes it 7.",
            "ammonia mole fraction 0.3; result in K",
            "IAPWS, Guideline on the IAPWS Formulation 2001 for the Thermodynamic Properties of "
            "Ammonia-Water Mixtures, equation 9, http://www.iapws.org/relguide/nh3h2o.pdf"),
        "supercooled-gibbs": (
            "The Gibbs energy was returned without its scale factor R times T_LL.",
            "273.15 K, 0.101325 MPa; result is stated to be in kJ/kg",
            "IAPWS, Guideline on Thermodynamic Properties of Supercooled Water, equation 1, "
            "http://iapws.org/relguide/Supercooled.html"),
    },
    "Wind energy": {
        "hub-pressure": (
            "Pressure at hub height was left in hPa in the ideal gas equation. The fix converts "
            "it to Pa.",
            "101325 Pa at height 0, hub at 80 m, 288.15 K; result in kg/m³", NONE +
            " Please also look at the rule used for pressure with height, 1 hPa per 8 m"),
        "power-coefficient": (
            "Power was calculated at the table points and interpolated. The fix interpolates the "
            "power coefficient and then calculates power.",
            "wind 5 m/s; coefficient 0.4 at both 4 and 6 m/s; rotor 80 m; density 1.225 kg/m³; "
            "result in W",
            "Gasch, R. and Twele, J. (2010), Windkraftanlagen, 6th ed., pp. 35ff and 208; "
            "Hau, E. (2008), Windkraftanlagen, 4th ed., p. 542"),
    },
    "Thermal comfort": {
        "relative-air-speed": (
            "The air speed caused by the person's movement replaced the measured air speed. The "
            "fix adds the two.",
            "measured speed 0.2 m/s, metabolic rate 2 met; result in m/s", NONE),
        "en-lower-limits": (
            "The lower limits of the three categories were 2, 3 and 4 °C below the comfort "
            "temperature. The fix makes them 3, 4 and 5 °C.",
            "air and radiant temperature 25 °C, running mean 20 °C, air speed 0.1 m/s; result is "
            "the lower limit of category I in °C",
            "EN 16798-1:2019"),
    },
    "Colour, vision and light": {
        "pupil-log": (
            "The formula used the natural logarithm. The fix uses base 10.",
            "luminance 100 cd/m², field 60° by 60°; result in mm",
            "Barten, P. G. J. (1999), Contrast Sensitivity of the Human Eye, doi:10.1117/3.353254. "
            "The fix also cites Watson and Yellott (2012), doi:10.1167/12.10.12"),
        "air-co2-ppm": (
            "CO2 in parts per million went straight into a formula that adds it to percentages. "
            "The fix converts it first.",
            "wavelength 0.555 µm, CO2 360 ppm; result is the King factor of air",
            "Bodhaine, B. A. et al. (1999), On Rayleigh Optical Depth Calculations, J. Atmospheric "
            "and Oceanic Technology 16, 1854-1861"),
        "hsl-saturation": (
            "The special rule for grey was applied at saturation 1. The fix applies it at 0.",
            "hue 0, saturation 1, lightness 0.5; results are red, green, blue",
            "Smith, A. R. (1978), as cited by the function, with Wikipedia and EasyRGB"),
        "gaussian-fwhm": (
            "The stated width was used directly in exp(-(x/width)²). The fix converts the full "
            "width at half maximum to a standard deviation first.",
            "peak 555 nm, full width at half maximum 20 nm; value at 565 nm", NONE),
    },
    "Signals, images, sound and curve fitting": {
        "known-sign-root": (
            "When the sign did not match, the function returned the complex conjugate of the root. "
            "The fix returns minus the root.",
            "square 3 - 4i, approximate root -2 + i; the number shown is |result² - (3 - 4i)|",
            NONE),
        "exp-gaussian": (
            "Inside the error function, a division by sigma was missing.",
            "x = 1, amplitude 1, centre 0, sigma 2, gamma 0.5",
            "Wikipedia, Exponentially modified Gaussian distribution. Please check against a "
            "textbook or paper too"),
        "shape-of-peak": (
            "Where both curvatures are equal, a peak was given the value for a pit. The fix "
            "reverses the sign there.",
            "a round bright peak: both second derivatives equal to -4",
            "Koenderink, J. J. and van Doorn, A. J. (1992), Surface shape and curvature scales, "
            "Image and Vision Computing 10, 557-564, doi:10.1016/0262-8856(92)90076-F"),
        "rms-spectrum": (
            "The root-mean-square level from a spectrum was not divided by the frame length. The "
            "fix divides the mean square by it.",
            "magnitude 1 in all 5 bins, the spectrum of a frame of 8 samples", NONE),
        "octave-reference": (
            "The level in decibels was calculated from the power alone. The fix divides by the "
            "square of the reference pressure.",
            "power in the band 4e-4 Pa², reference pressure 2e-5 Pa; result in dB", NONE),
    },
}


def definition(text, bug):
    return next(n for n in ast.parse(text).body if getattr(n, "name", None) == bug.function)


def change(clones, bug):
    sides = []
    for before in (True, False):
        node = definition(source(clones, bug, before), bug)
        if ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        sides.append(ast.unparse(node).splitlines())
    return [line for line in difflib.unified_diff(*sides, n=0, lineterm="")
            if not line.startswith(("---", "+++", "@@"))]


def permalink(clones, bug):
    """The function as it was before the fix, with the docstring to be judged."""
    repo = f"{clones}/{bug.repo.split('/')[1]}"
    old, new = subprocess.run(["git", "-C", repo, "rev-parse", bug.fix + "^", bug.fix],
                              capture_output=True, text=True, check=True).stdout.split()
    node = definition(source(clones, bug, True), bug)
    base = f"https://github.com/{bug.repo}"
    return (f"{base}/blob/{old}/{bug.path}#L{node.lineno}-L{node.end_lineno}",
            f"{base}/commit/{new}")


def show(result):
    if isinstance(result, list):
        return "[" + ", ".join(show(x) for x in result) + "]"
    if not isinstance(result, str):
        return f"{result:.6g}"
    return "stopped with an error"


def link(par, text, url):
    rid = par.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    tag = OxmlElement("w:hyperlink")
    tag.set(qn("r:id"), rid)
    run = par.add_run(text)
    run.font.color.rgb, run.font.underline = RGBColor(0x05, 0x63, 0xC1), True
    tag.append(run._r)
    par._p.append(tag)


def line(doc, label, text=""):
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(4)
    par.add_run(label + " ").bold = True
    par.add_run(text)
    return par


QUESTIONS = (
    ("Source you used", "title, edition, equation or page"),
    ("Which version agrees with it?", "☐ new   ☐ old   ☐ neither   ☐ cannot settle"),
    ("The equation or rule, with units",
     "from the source, not from the code; do not mention the mistake"),
    ("Result for the input above, worked out from the source", "or: not practical"),
    ("Could a researcher plausibly make this mistake?", "☐ yes   ☐ no   ☐ not sure"),
    ("The old documentation, on this point",
     "☐ right   ☐ same mistake   ☐ right in its text, wrong in an example   ☐ does not say"),
    ("Comments", ""),
)

INTRO = (
    "Second Witness is a study of whether an AI assistant finds more mistakes in scientific code "
    "when it writes tests from the documentation without seeing the code. The study needs real "
    "mistakes whose right answer is known. This form lists {n} candidates that public research "
    "libraries have already corrected.",
    "Your job is to decide what is right from the scientific source. The library may have fixed "
    "the mistake wrongly, or fixed something that was not wrong. If neither version agrees with "
    "the source, or the source does not settle it, please say so: that candidate is then dropped.",
)
STEPS = (
    "Do only the sections in your field.",
    "Find the source first and write down its equation. Then compare the two versions.",
    "The source named here is the one the function or its fix cites. Use a better one if you know it.",
    "For the question about the documentation, open the old version and read only the text and "
    "examples at the top of the function.",
    "Until you have finished, please do not open the study's bugs.py or README. They contain "
    "labels that an AI made, and yours should be independent.",
)


def main(clones, out):
    bugs = {b.bid: b for b in BUGS}
    listed = [bid for field in FIELDS.values() for bid in field]
    if sorted(listed) != sorted(bugs):
        sys.exit(f"form and bugs.py differ: {sorted(set(listed) ^ set(bugs))}")

    doc = Document()
    doc.core_properties.author, doc.core_properties.title = "Second Witness", "Reviewer form"
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(10.5)
    doc.add_heading("Second Witness: reviewer form", 0)
    for text in INTRO:
        doc.add_paragraph(text.format(n=len(bugs)))
    doc.add_heading("How to fill it in", 2)
    for text in STEPS:
        doc.add_paragraph(text, style="List Number")
    for label in ("Your name:", "Your field:", "Date:"):
        line(doc, label)
    doc.add_heading("Sections", 2)
    for field, items in FIELDS.items():
        doc.add_paragraph(f"{field} ({len(items)})", style="List Bullet")

    number = 0
    for field, items in FIELDS.items():
        doc.add_heading(field, 1).paragraph_format.page_break_before = True
        for bid, (claim, given, cited) in items.items():
            bug, number = bugs[bid], number + 1
            old, new = (show(value(source(clones, bug, b), bug)) for b in (True, False))
            before, commit = permalink(clones, bug)
            doc.add_heading(f"{number}. {bid}", 2)
            line(doc, "Function:", f"{bug.function}, in {bug.repo}")
            line(doc, "What the fix changed:", claim)
            line(doc, "Input:", given)
            line(doc, "Old result:", old).add_run("      New result: ").bold = True
            doc.paragraphs[-1].add_run(new)
            line(doc, "Source it names:", cited)
            par = line(doc, "Links:")
            link(par, "old version", before)
            par.add_run("   ")
            link(par, "the fix", commit)
            code = change(clones, bug)
            if code and len(code) <= 14:
                par = line(doc, "Code (- old, + new):")
                par.paragraph_format.keep_with_next = True
                run = doc.add_paragraph().add_run("\n".join(code))
                run.font.name, run.font.size = "Courier New", Pt(8)
            table = doc.add_table(rows=0, cols=2, style="Table Grid")
            for question, hint in QUESTIONS:
                cells = table.add_row().cells
                cells[0].text = question
                run = cells[1].paragraphs[0].add_run(hint)
                if "☐" not in hint:
                    run.italic, run.font.color.rgb = True, RGBColor(0x76, 0x76, 0x76)
            doc.add_paragraph()
    doc.save(out)
    print(f"{number} candidates in {len(FIELDS)} sections: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
