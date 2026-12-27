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

*Corrected at the end:* that mistake was not new. The report made after the scan,
[435](https://github.com/GeoStat-Framework/GSTools/issues/435), already names `SumModel.ratios`. It had been found by reading the code.
What GSTools shows is only that tests written with the new request bring it up, in all four sets for its two functions.

## Result: the request is dropped

```bash
python trials/extremes/count.py
```

| 80 functions | Present request | New request | Difference | Rule |
|---|---|---|---|---|
| Hidden mistakes caught | 57 of 330 (17.3 %) | 277 of 330 (83.9 %) | +66.7 points (95 % interval +58.7 to +74.1) | at least +10: holds |
| Ordinary mistakes caught | 439 of 582 (75.4 %) | 444 of 582 (76.3 %) | +0.9 (−3.0 to +5.3) | at least −3: holds |
| Sets with a false alarm | 18 of 160 (11.2 %) | 27 of 160 (16.9 %) | +5.6 (−1.2 to +12.5) | at most +5: **fails** |

It fails by one set: 8 more would have passed, and there are 9. It hangs on my reading of the 21 sets that the two readers did not settle. I wrote
the answers down before counting ([mine.json](results/mine.json)). If each of those is settled for the new request, the difference is −2.5 points, and
if each is settled against it, +10.6. I am not going back to them now that I know what they decide.

**The hidden mistakes, by sort**: *small* 2 of 92 with the present request and 76 with the new one, *large* 3 and 80, *remembered* 52
and 121 of 146. So the present tests are nearly blind to a wrong very small or very large result.

**Where the false alarms come from.** All of the rise is in python-control, 11 to 20 of 80 sets; filterpy has 7 and 7. Six
of the 20 are solvers of matrix equations, polynomial roots and an optimiser, given numbers ten or twelve powers of ten apart. There they lose
precision, up to 20 % in `dlqe` and 1.4 % in `lqr`, with no warning. The readers disagreed on whether that is a mistake of the code, and I
counted it as a false alarm, being in doubt. The request asks to leave out where decimal numbers themselves fail, but an author who does not
see the code cannot know how it calculates.

**Real mistakes.** This is the stronger reason. On these two libraries no mistake that I could reproduce was brought up only by a
very small or large number or a second call. I reproduced these, from tests that both readers side with:

| | Present | New |
|---|---|---|
| python-control: matrices as text, as documented, are refused (`ss`, `ctrb`, `ss2tf`) | yes | yes |
| `ss2tf` with four matrices ignores the names given | yes | yes |
| `singular_values_response` takes limits in Hz as rad/s | yes | yes |
| `markov` stops when the data are shorter than `m` | yes | yes |
| `unwrap` stops on whole numbers | yes | yes |
| `nichols_grid` stops on a list of magnitudes | yes | yes |
| `ss` keeps a state without effect in spite of `remove_useless_states` | yes | no |
| filterpy: `update` and `update_steadystate` stop on plain numbers, also in the documented example | yes | yes |
| `GHKFilter.VRF`, a ratio of variances, is negative; `VRF_prediction` is wrong too | yes | yes |
| `HInfinityFilter.get_prediction` gives the wrong shape when no control input is given | yes | yes |
| `FadingKalmanFilter.get_prediction`, the same | no | yes, by an ordinary test |

The variances of `GHKFilter` were compared with an exact solution of its equations and with a simulation, which agree with each other.

**None is reported.** python-control follows NumPy's AI policy, so a person must read every word first. The owner of filterpy writes that
he is flooded with AI submissions, and the variance formulas were already the subject of
[a closed pull request](https://github.com/rlabbe/filterpy/pull/354).

**What did not go as written.**

- *Not blind.* A test called `test_input_in_other_units` gives away its request, to the two readers and to me. On most of the sets that
  I settled against the new request, I could tell.
- One set of the new request had no answer within 10 minutes and was asked for again.
- Two sets, one for each request, never name the method they check, so the tool gives no result for them. They count as no false alarm. Their
  tests were still run against the planted mistakes.
- GLM gave no usable answer on two sets. I read them.
- In python-control only 13 of the 40 functions return a decimal number that *small* and *large* can change. Most return systems, plots or complex numbers.

**What it does not show.** The hidden mistakes were made for the request, so 84 % says that the author does as asked, not that such
mistakes are common. Two libraries without one do not show that they are rare either: GSTools has several.
