# Trial: 40 functions drawn at random

**Question.** If the tool goes over a library one function at a time, how many of
its alarms are real mistakes, and how many waste the reader's time?

This file was committed before any function was run. Results are added below.

## Rules, fixed in advance

- 20 functions each from fluids 1.3.1 and ht 1.2.0, drawn by `draw.py` with a fixed
  seed from the public functions whose docstring contains an equation. The list is
  `drawn.txt`. None is replaced after the draw.
- One run each: `secondwitness witness ... --model claude-sonnet-5-6 --gaps`, tool
  version 0.2.0. A run that fails for a technical reason is repeated once.
- An **alarm** is a test that disagrees with the code, or a line under "not settled"
  that says an equation, a constant or an example looks wrong. Alarms about the same
  point count once. The other lines are **questions**: counted, not checked.
- Each alarm is checked against the source the function cites, or another published
  source if that one cannot be opened, and gets one label:
  - **real**: the source shows that the code or the docstring is wrong
  - **false**: it does not, or the test itself is wrong
  - **open**: no source could be reached that settles it
- For real ones: whether the code, the docstring or both are wrong, and whether it
  was already reported.
- Alarms are checked by an AI assistant (Claude). No person has checked them unless
  the text says so.

Mistakes found here are not used in the study in `study/`, because they were found by
the tool that the study tests.

---

# Results, 24 December 2026

| | |
|---|---|
| functions run | 40, one run each, none repeated |
| tests | 800 agreed, 61 disagreed |
| functions with an alarm | 17 |
| alarms, counted by point | 29 |
| ... real | 20, in 12 functions |
| ... false | 2 |
| ... open | 7 |
| questions, counted and not checked | 57 |

Of the 20 real ones, **8 make the function return a wrong number for ordinary
inputs**, in 6 functions. 4 are crashes or wrong results at special inputs. 8 are
only in the documentation.

**Read this first.** All labels were given by one AI model (Claude Opus 5.6). The
tests came from a model of the same family (Claude Sonnet 5.6). No person has checked them and
the libraries' authors have not confirmed them. This is one run on two libraries by
the same author, so the numbers say little about other code.

## Wrong numbers for ordinary inputs

| Function | What is wrong | Example | Checked against |
|---|---|---|---|
| `fluids` `Clift` | for 4e5 < Re < 1e6 uses 0.19 log10(Re) - 0.49; should be 0.1 | Re 7e5: 0.621, should be 0.095 | [Cheng 2009](https://dr.ntu.edu.sg/bitstream/10356/83918/2/Comparison_of_formulas_for_drag_coefficient_and_settling_velocity_of_spherical_particles%5B1%5D.pdf) and [Subramanian's notes](https://lin-web.clarkson.edu/projects/subramanian/ch330/notes/Drag%20on%20Spherical%20Particles%20and%20Steady%20Settling%20Velocities.pdf), both quoting Clift et al. |
| `fluids` `K_branch_diverging_Crane` | a 60° wye with a branch over 2/3 of the run gets H = 0.3, J = 0; Crane's table 2-3 gives H = 1, J = 2 for 0-60° | equal pipes, half the flow: 0.75, should be 0.52 | [Crane's errata](https://web.archive.org/web/20200125134233if_/http://flowoffluids.com:80/media/1002/metric-errata-document-nov2012.pdf), table 2-3 and figure 2-16 |
| `ht` `Nu_horizontal_plate_VDI` | upper surface: exponent +20/11 should be -20/11 | its own example: 203.9, should be 162.0; air, Ra 1e8: 94, should be 51 | [HAW Hamburg thesis](https://reposit.haw-hamburg.de/bitstream/20.500.12738/6100/1/Bachelorthesis.pdf), table 17, quoting the VDI atlas |
| `ht` `Stephan_Abdelsalam` | water and cryogenic: X3 uses the heat of vaporization; should be Cp times Tsat | water at 1 atm, 100 kW/m²: 14000, should be 8890 W/m²K | [a 2024 Purdue review](https://engineering.purdue.edu/mudawar/files/articles-all/2024/2024-12.pdf), table of correlations |
| same | default wall density is 8.96 kg/m³; copper is 8960 | nitrogen: h too low by a factor of 2.24 | the unit in its own docstring |
| same | a contact angle given by the caller is ignored | any angle gives the same result | its own docstring |
| `ht` `h_boiling_Amalfi` | Bond number 4 and up: the angle's exponent is 0.135; should be 0.248, as its docstring says | 30° plate: 5% too high | [OSTI 1474468](https://www.osti.gov/servlets/purl/1474468), equation 2 |
| `ht` `Nu_Yamagata` | leading constant 0.0138; should be 0.0135 | 2% too high | [IntechOpen 69637](https://www.intechopen.com/chapters/69637), quoting Yamagata |

Most of these sources quote the original paper. We could not open the originals.
All eight were reported on 24 December 2026, in
[fluids 118](https://github.com/CalebBell/fluids/issues/118) and
[ht 29](https://github.com/CalebBell/ht/issues/29). No answer yet.

## The other alarms

| Function | Alarm | Label |
|---|---|---|
| `F_LMTD_Fakheri` | R within rounding of 1 gives 0.938 instead of 0.993 | real, special input |
| `effectiveness_from_NTU` | two shells with Cr = 1 divides by zero; the limit exists | real, special input |
| same | crossflow with Cr = 0 divides by zero; the docstring gives the answer | real, special input |
| `Stephan_Abdelsalam` | an unknown correlation name is accepted and treated as a refrigerant | real, special input |
| same | general equation written with X3; the code uses X4, which is right | real, documentation |
| same | saturation temperature given in Pa | real, documentation |
| `effectiveness_from_NTU` | missing minus sign in the approximate crossflow equation | real, documentation. Already in [ht PR 23](https://github.com/CalebBell/ht/pull/23) |
| same | one exponent is 2 where it should be n | real, documentation |
| `Ft_aircooler` | "Error is < 0.1%"; against the exact one-row solution it reaches 1% | real, documentation. The coefficients were not checked |
| `SA_torispheroidal` | S1 needs alpha_1, not alpha | real, documentation |
| `A_multiple_hole_cylinder` | holes are parallel to the axis, not perpendicular | real, documentation |
| `calc_Cr` | one heat capacity annotated as `int` | real, documentation |
| `A_multiple_hole_cylinder` | no count in the sum | false: the sum can run over single holes |
| `Kim_Mudawar` | five tests disagree | false: the test used 7,000 where its own formula gives 7,000,000 |
| same | quality of exactly 0 or 1 divides by zero | open |
| `K_branch_diverging_Crane` | tees between 2/3 and 1: code and docstring contradict each other | open: Crane gives no rule there |
| `entrance_angled` | 0.57 may be Rennels' constant and not Idelchik's 0.5 | open |
| `h_boiling_Amalfi` | largest angle may be 70° and not 45° | open. If so, results for small channels are 63% too high |
| `dP_ESDU_high_fin` | the acceleration term | open |
| `dP_Zukauskas` | which textbook value the example matches | open |
| `turbulent_Petukhov_Kirillov_Popov` | which paper the constants come from | open |

A search of both libraries' issues and pull requests found an earlier report only for
the one marked above.

## What it says about the tool

- **Which part found them.** 17 alarms came from the "not settled" list and 12 from
  tests that disagreed. The list found `Clift`, the VDI sign and `Yamagata`, where
  code and docstring share the mistake and every test passed.
- **The questions are the noise.** 57 lines asked about things such as an input of
  exactly zero. A reader has to go through them to reach the 29 alarms.
- **False alarms were few, but 7 could not be settled** without paid papers.

The rules said an alarm is a line about an equation, a constant or an example. Three
lines about other statements in the documentation (hole direction, a unit, a type) are
counted as alarms too. Everything the runs printed, and their tests, is in `runs/`.
