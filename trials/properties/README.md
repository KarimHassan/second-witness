# Testing what must be true when the formula is not stated

25 December 2026. This part was written before the new request, and before any test of the two
applications below.

In [the trial before](../planted/README.md) most misses among calculations were in
quantities that the documentation names without a formula. The author is told not to test a formula it
only remembers. So `calculate_calmar` could skip its calculation for every list of trades, and no
test noticed. Some things hold for any sensible formula: the result is not the same for every input,
it goes up or down with an input, it has a sign. The new request asks for tests of these. The danger is
the one the present wording was written against: tests that fail on correct code.

**Applications**, chosen by three agents that looked for documented calculations without a
formula, and installed and imported the code, but were told not to judge whether it is right.

- *For wording the request*: [CellSim](https://github.com/Rockman6/CellSim) at `3909896`.
- *For the test*: [Akkudoktor-EOS](https://github.com/Akkudoktor-EOS/EOS) at `18ebeab`, which plans the
  energy use of a house. The new request is not run on it before its wording is settled, and is not changed after.

**Functions.** 40 of the public documented functions and methods of EOS annotated to return a
number or an array of numbers, drawn at random with seed 0. For CellSim 20 in the same way.

**Tests.** For each function two sets with the present request (version 0.10.0) and two with the
new one, by Claude Sonnet 5.6. `run.py` holds everything.

**Mistakes** are planted as in the trial before: up to 4 places for each function.

**Counted, on EOS.**

1. *Caught*: the share of planted mistakes that a set notices, over the two sets of each request. A mistake
   that GPT-6.3 Astra and GLM-5.4 both say changes no result is left out.
2. *False alarms*: every set in which a test fails on the real code is read by both models, who see the
   code, the documentation and the failing tests, and not which request they come from. For each failing test they say
   whether the documentation is on the side of the test, or the test expects something that is not stated, or the test
   is itself wrong. A set gives a false alarm if both put at least one of its failing tests in the
   last two kinds. If they differ on a set, I read it, without knowing the request, and
   decide; how many is reported.

**Rule.** The new request replaces the present one if, on EOS, it catches at least 5 percentage points more and
false alarms are at most 5 points more of the sets (80 for each request). Otherwise it is
dropped. Both numbers are reported with their intervals, drawn again by function.

## Added after CellSim, before anything was run on EOS with a changed request

On CellSim the wording was kept as first written. Its two sets caught 91 of 150 mistakes against 87 with
the present request. Reading the failures showed another cause of false alarms: a function takes an object of a
class from elsewhere in the package, the author cannot see how it is made, guesses its field
names, and every test stops. So a second change is tested beside the first, each alone against the present
request, on the same functions and mistakes and by the same rule:

- *properties*: the new wording described above.
- *types*: the present wording, and an outline of the package's own classes that the function takes or
  returns: documentation, fields or `__init__`, no other code. In EOS 15 of the 40 drawn functions have any.

For *types* one more way to pass is set now, since its aim is fewer false alarms: it also replaces the
present request if false alarms fall by at least 5 points of the sets and it catches no
less. If both changes pass, both are used, and that they work together is not shown by this trial.

The two sets with the present request had been written for EOS by then. I had seen that they ran, not
what they said.

## Result: neither is kept

```bash
python trials/properties/count.py eos.json alarms-astra.json alarms-glm.json effect-astra.json effect-glm.json mine.json ../tests/eos
```

(in `results`). Six of the 111 planted mistakes change nothing according to both readers and are left out.

| On EOS | Caught | False alarms | Sets with a passing test |
|---|---|---|---|
| present request | 65 of 210 (31.0 %) | 9 of 80 (11.2 %) | 59 |
| *properties* | 68 of 210 (32.4 %) | 14 of 80 (17.5 %) | 54 |
| *types* | 83 of 210 (39.5 %) | 17 of 80 (21.2 %) | 59 |

| Against the present request | Caught (rule: +5 points) | False alarms (rule: at most +5) |
|---|---|---|
| *properties* | +1.4 (95 % interval −0.6 to +4.2) | +6.2 (−1.2 to +15.0) |
| *types* | +8.6 (0.0 to +18.2) | +10.0 (−1.3 to +21.3) |

*Properties* fails both conditions. *Types* catches enough more and gives too many false alarms. The intervals are
wide: 40 functions are few, and none of the four differences is far from zero on its own.

**Why *types* gives more.** Twelve of its 17 false alarms are sets in which the readers blame the test and
not a guess. In most of them the author builds the object with the right names, and the class then
refuses it by a rule that no outline shows, such as "At least one inverter is required". Without
the outline the author sometimes gave up and skipped all its tests, which counts as neither. So these failures come before the
checked function is ever called. The tool could tell them apart by itself, and does not yet.

**How well the tool does on EOS at all.** 31 % is far from the 60 % of all planted mistakes on freqtrade. For
7 of the 40 functions neither set with the present request has a single passing test, and for others only a
trivial one, mostly because the function needs an object that the author cannot make from what it sees.

**What did not go as written.**

- The first list of drawn functions was drawn again before any test was written, because the tool named functions in
  folders without `__init__.py` wrongly. That is mended.
- An empty `__init__.py` was added to the copy of CellSim, whose top folder has none.
- Planting on EOS was run twice. The first run copied the package without a folder and was thrown away. The
  second also checks that an unchanged copy gives the same result as the original.
- `server.dash.wizard` starts `git` when it is loaded, which the protection stops, so its function could not be checked in
  any set.
- Fifteen sets have a failing test in `results/eos.json` and none for the readers to judge: the tests
  failed while they were being set up, which the tool lists apart. In the twelve sets for `count_records` the
  protection stopped them, since EOS starts `git` to name its version. They are counted as no
  false alarm and catch nothing, by the same measure for all three.
- The two readers differed on two sets, one because GLM gave no answer. I read both. One could be seen either
  way, and since its code showed that it had the outline, I counted it against *types*. The
  decision is the same without it.

The code of both changes is in [changes.patch](changes.patch), and the tests are in [tests](tests).
