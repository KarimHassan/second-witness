# Very small and very large numbers, and a second call

27 December 2026. This part was written before the new request, before any function was drawn, and before any test of
the libraries below.

The [scan of GSTools](../scan-gstools/README.md) ended with three reported mistakes, and the tests had found none of them.
Tests written from documentation use ordinary numbers and call a function once on a new object. The three needed a variance
of 1e-8, a length of 1e5, and a second call on the same object. The new request asks for such tests as well.

**Libraries.**

- *For wording the request*: GSTools at `8ba42a8`, whose mistakes suggested the idea. No number from it counts.
- *For the test*: [python-control](https://github.com/python-control/python-control) at `bfe9380` and
  [filterpy](https://github.com/rlabbe/filterpy) at `f8f1cfb`. Neither was used in a trial before. They were taken because they
  calculate, are documented, have both functions and objects that are called repeatedly, and load here. No one
  looked for mistakes in them. The new request is not run on them before its wording is settled, and not changed after.

**Functions.** From each, 40 at random with seed 0, out of the functions that `check --all` lists, contain
arithmetic, and return something other than a constant. 20 from GSTools in the same way.

**Tests.** For each function two sets with the present request (0.13.0) and two with the new one, by Claude Sonnet 5.6.

**Planted mistakes, of two sorts.**

- *Hidden*, three for each function, made by putting the function inside another one:
  - *small*: every number in the result nearer to zero than 1e-8 becomes 0;
  - *large*: every number in the result beyond 1e6 becomes 1e6, with its sign;
  - *remembered*: a method gives its first result again whenever it is called on the same object; a function of two or
    more inputs gives it again whenever its first input is the same.

  *Small* and *large* are counted only for functions that returned a decimal number in some call by some set, and
  *remembered* not for functions of one input. The author of the tests is never told these limits.
- *Ordinary*, as in the trials before: up to 4 places for each function, changed by `../planted/plant.py`. One that GPT-6.3 Astra and
  GLM-5.4 both say changes nothing is left out.

**False alarms** as before: both models read every set with a failing test, without knowing its request. A set is a false alarm
if both say of at least one failing test that it is itself wrong or expects something not stated. Where they
differ I decide without knowing the request. In doubt it is a false alarm, for both requests alike.

**Rule**, on both libraries together. The new request is taken into the tool if all three hold:

1. it catches at least 10 percentage points more of the hidden mistakes;
2. false alarms are at most 5 points more of the sets (160 for each request);
3. it catches at most 3 points less of the ordinary mistakes.

Otherwise it is dropped. Intervals are drawn again by function.

**Also counted, and not in the rule.** The hidden mistakes are of the kind that the request asks for, so the first condition
only shows that it does what it says. Whether that is worth having shows in real mistakes: those in the two libraries that
a test brought up, that both readers side with, and that I reproduced. They are listed for each request, also if there are none.

## Added after GSTools, before any test of the two libraries was written

The wording was changed once: how far to go, and to leave out where decimal numbers themselves fail, since a few tests had failed
from rounding alone. It is in [request.txt](request.txt) and is not changed any more. On the 20 functions of GSTools, whose numbers do
not count, the hidden mistakes caught went from 28 to 80 of 100. It also brought up a real mistake that the
scan had missed: the ratios of a `SumModel` are wrong when its variance is below about 1e-8.

The 80 functions were drawn after that. One module, `filterpy.examples.RadarUKF`, does not load, so its function
has no tests with either request.
