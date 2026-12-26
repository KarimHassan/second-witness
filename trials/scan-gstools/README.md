# Fifth scan: GSTools

27 December 2026. [GSTools](https://github.com/GeoStat-Framework/GSTools), geostatistics, at `8ba42a8` (the latest main),
with what became version 0.13.0.

Two others were looked at first and left. pingouin has one maintainer, who asks for less AI work to review, and others are
auditing it already. python-control follows NumPy's AI policy: a person must read every word before it is posted.
GSTools welcomes bug reports, and its contributing guide says nothing about AI.

243 functions and methods that calculate were checked with `check`, one set of tests each, by Claude Sonnet 5.6. 182 agreed
with their tests, 58 did not, and 3 gave no result.

Four agents read the disagreements and the remarks on the documentation, and tried to refute each. What they left went to a
second four, told not to trust the first. The answers are in [verified.json](verified.json): 38 points where the
code is wrong stood, and 3 where the documentation is. These are readings by a model. What is marked with a number below I
reproduced myself on main and on the release 1.7.0, with a reference of my own.

## Reported

| | What | Reference |
|---|---|---|
| [435](https://github.com/GeoStat-Framework/GSTools/issues/435) | `SRF` returns a constant field for a variance of 1e-8 or less | with the same seed the field scales with the root of the variance |
| [436](https://github.com/GeoStat-Framework/GSTools/issues/436) | `integral_scale` of a spherical model with `len_scale=1e5` is -1 | the integral by hand, 3/8 of `len_scale` |
| [437](https://github.com/GeoStat-Framework/GSTools/issues/437) | `CondSRF` ignores a new `ext_drift` at the same positions | the kriging system solved with numpy |

None was found in the project's issues and pull requests. The repairs proposed in the first two were tried on a copy:
the numbers become right and the project's tests still pass.

## Who found them

Not the tests. All three reported mistakes, and by my count about 26 of the 38 points, were found by the agents while they
read the code around a disagreement. The functions concerned had agreed with their tests or were not checked. About 12 points come
from a test that disagreed, among them `set_len_weights` with `skip`, the axes of `PGS`, and explicit thresholds of `discrete`.
Two of those 12 had been reported by others before, in pull requests 423 and 429.

Tests written from the documentation use ordinary numbers: a variance of 2, a length of 10. The three mistakes need a very small or
very large number, or a second call on the same object. So this scan says as much for a careful reading of the
code as it does for the tool.

## Left for later

Confirmed by both readers and not reported yet, so as not to flood the project. The most important:

- `Normalizer.fit` for `BoxCox` can settle on a value that makes all data one number, for example for permeability in m². A user
  met it in [329](https://github.com/GeoStat-Framework/GSTools/issues/329), closed without the cause being found.
- `SumModel.set_len_weights` with `skip` divides by the ratio of the wrong model.
- `SumModel.fit_variogram` ignores `sill`.
- `pykrige_vario` leaves out `geo_scale`.
- `PGS` puts field values half a cell too high in the lithotype map.
- `vario_estimate` ends the whole Python process when every point is masked.

## What it showed about the tool

The covariance models, the core of the library, were first left out: how to make one is said in the base class, in another file.
`check` now follows a class through the package. That brought 64 more methods within reach, and 48 of them were in this scan: 30 agreed with their tests, 16 did not, and 2 gave no result.
