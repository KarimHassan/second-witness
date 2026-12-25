# Failures that never came to the function, and the outline of classes again

25 December 2026. This part was written before either application below was run, and after the
replay described first.

In [the trial before](../properties/README.md) an outline of the classes a function takes helped the author
catch more planted mistakes and gave too many false alarms. Most of these came before the function was ever
called: the test could not build an object. The tool now shows such a test in a line of
its own, "could not make the X to call the function with, so they most likely say nothing", and not as a disagreement. The strict
conditions for this stand at the top of `secondwitness/unmade.py`. Everything else stays a disagreement.

## Replay on tests already read

```bash
python trials/reach/replay.py EOS/src
```

The tests written for EOS in that trial were run again with this. The two readers had said for each failing test who is right.
False alarms, by the reading of GPT-6.3 Astra: 9 to 9 sets with the present request, 14 to 14 with
*properties* and 17 to 10 with *types*. No test that either reader had called right about the documentation
was put apart. This shows what the change does to known cases. It was written because of them, so it proves nothing about others.

It is the fourth version. The first put apart every failing test that had not called the function, and gave 5, 5 and 5 on the
same tests. Reviewers, agents asked to make it hide a real disagreement, did so in more than ten ways: a wrong
default value, a setter, an overridden method, a result made while the module loads. The second asked for an object that
could not be made: 9 to 8, 14 to 14 and 17 to 6. New reviewers got past it with a cached result, an input
that the function had changed in an earlier test, and an object made from a wrong result. The third also reads the test
file and runs these tests again without the others: 9, 14 and 8. A last round found an expected value taken for an input, and an
object that the documentation itself shows. The fourth is stricter once more, and nothing is hidden any longer: `check`
prints these tests with a code of their own.

The third and fourth were written while the tests of the two applications below were being written and
the mistakes planted. No failure of those tests had been read by then.

## The test: the outline of classes, on applications not used so far

**Applications**, from the list made for the trial before by agents that did not look for mistakes:
[Vibe-Trading](https://github.com/HKUDS/Vibe-Trading) at `47e1b89` (package `agent/src`) and
[open-net-worth](https://github.com/open-net-worth-ai/open-net-worth) at `dcf0a83` (package `backend`).

**Functions.** From each, 40 documented public functions and methods annotated to return a number or an array of numbers, drawn at random with
seed 0, or all if there are fewer.

**Tests, mistakes, readers and counts** as before, with `trials/properties/run.py` and `alarms.py`: two sets for each request and
function by Claude Sonnet 5.6, up to 4 planted mistakes for each function, false alarms read by GPT-6.3 Astra and
GLM-5.4. Both requests are run with the new conditions, so tests put apart by them are no
false alarms for either. Where the readers differ I decide, and in doubt against the outline.

**Rule**, on both applications together. The outline is taken into the tool if it catches at least 5 percentage points more, with false
alarms at most 5 points more of the sets; or if false alarms fall by at least 5 points and it catches no less.
Otherwise it is dropped for good.

**The conditions themselves** are checked on the same runs: every test it puts apart is read by both models, who are asked
who is right as for the others. If both side with the documentation in more than 1 in 50 of these tests, they are dropped as well.

## Result

```bash
python trials/reach/count.py
```

| 80 functions | Caught | Sets with a false alarm |
|---|---|---|
| present request | 214 of 486 (44.0 %) | 42 of 160 (26.2 %) |
| with the outline of classes | 230 of 486 (47.3 %) | 34 of 160 (21.2 %) |
| difference | +3.3 points (95 % interval −1.1 to +8.3) | −5.0 points (−11.3 to +1.2) |

**The outline is taken into the tool**, by the second way to pass: false alarms fall by at least 5 points and it catches no less.
It is exactly at the limit, and it hangs on my reading of the 7 sets on which the two readers differed. I read them without
knowing the request and wrote the answers down before counting ([mine.json](results/mine.json)): three on whether an error message of
Anthropic "states" a limit, two on results that are rounded without a word of it, one on months without spending that are left out, and one on file names. If the
readers' doubt is always settled against the outline the fall is 2.5 points, and always for it 6.9.

What speaks for it beyond the limit was looked at afterwards. The two requests are word for word the same unless the function has such classes. Only 10 of the 80 have.

| | Caught, present | Caught, outline | False alarms, present | False alarms, outline |
|---|---|---|---|---|
| 10 functions with an outline | 7 of 62 | 24 of 62 | 11 of 20 | 4 of 20 |
| 70 without | 207 of 424 | 206 of 424 | 31 of 140 | 30 of 140 |

**The conditions are kept.** In these runs they put tests apart in 8 sets, all of Vibe-Trading. Both models read up to three
tests from each line, 25 in all, and neither found one where the documentation is on the side of the test. That
is few: 25 tests cannot show a rate below 1 in 50.

**What did not go as written.**

- An empty `__init__.py` was added to the copy of open-net-worth, whose `backend` has none, and its functions were drawn again
  before any test was written.
- open-net-worth makes a folder in the user's home as it loads, which the protection stopped. The tool now gives the tests a home folder of
  their own. Vibe-Trading needed one more package, `rich`.
- The tests were run again at the end with the final conditions, and the readers got what the tool said then.

A false alarm in about one set in four is a lot. By Astra's reading more than half of these sets hold a test that is
itself wrong, and the others expect something the documentation does not say.
