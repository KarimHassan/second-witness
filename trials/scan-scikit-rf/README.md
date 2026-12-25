# Fourth scan: scikit-rf

26 December 2026. [scikit-rf](https://github.com/scikit-rf/scikit-rf) at `22d6dc7b` (the latest master), version 0.12.1.

Its `AGENTS.md` asks for changes checked against a reference and does not exclude issues found with AI. A maintainer has
complained of many AI contributions with [sloppy messages](https://github.com/scikit-rf/scikit-rf/pull/1507). So only
the most important points were reported, each short and with a reference.

213 functions and methods that calculate were checked with `check`, one set of tests each, by Claude Sonnet 5.6: `mathFunctions`,
`tlineFunctions`, the functions of `network`, the transmission lines of `media`, and `qfactor`. In 70 some test disagreed.

Five agents then read the disagreements and the remarks on the documentation, and tried to refute each. What they left went to a second
one, told not to trust the first. The answers are in [verified.json](verified.json), 29 points where the code is wrong and
11 where the documentation is. These are readings by a model. What is marked with a number below I
reproduced myself on master, with a reference of my own.

## Reported

| | What | Reference |
|---|---|---|
| [1576](https://github.com/scikit-rf/scikit-rf/issues/1576) | `z_active`, `y_active` are wrong for complex port impedances with power waves, the default: 82+90j for a 100 ohm resistor. `s2y_active` gives 0 for an integer `z0` | V/I from Kirchhoff's laws on 200 random 3-ports; the corrected formula agrees to 1e-14 |
| [1577](https://github.com/scikit-rf/scikit-rf/issues/1577) | `innerconnect` joins the wrong ports for `num > 1` and `k > l` | the same joints one at a time, and in the other order |
| [1578](https://github.com/scikit-rf/scikit-rf/issues/1578) | `CPW` gives a wrong impedance or nan on thin substrates | elliptic integrals to 40 digits |

None was found in the project's issues and pull requests.

## Left for later

Confirmed by both readers and not reported yet, so as not to flood the project:

- `Coaxial.from_Z0_Dout` ignores the filling when it is given as `dielectric`: 34.5 ohm instead of 50.
- `MLine` with `model='wheeler'`: one term of the thickness correction stands outside the square root.
- `MLine` and `CPW` give nan for `ep_r = 1`.
- `Qfactor.fitted_s` leaves out part of what `NLQFIT7` and `NLQFIT8` fitted.
- `mathFunctions.null` misses null vectors of wide matrices and conjugates those of complex ones.
- `electrical_length_2_distance` returns 0 for a real angle on a lossless line. The angle is meant to be complex, which the
  documentation does not say.

Two more, `s_def` lost by `stitch` and others, and `parallelconnect` with complex impedances, were found by somebody else
as well. Their pull requests, 1574 and 1575, were opened during the scan.

A matter of tolerance in `is_symmetric` had been [declined](https://github.com/scikit-rf/scikit-rf/pull/1507) before and was left alone.

## What it showed about the tool

All 213 runs stopped at first: the tests are saved inside the repository, and pytest read the project's own `conftest.py`,
which needs a package that was not installed. That is mended in 0.12.1. The saved tests were run again without new calls to the model.
