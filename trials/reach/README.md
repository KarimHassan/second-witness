# Failures that never came to the function, and the outline of classes again

25 December 2026. This part was written before either application below was run, and after the
replay described first.

In [the trial before](../properties/README.md) an outline of the classes a function takes helped the author
catch more planted mistakes and gave too many false alarms. Most of these came before the function was ever
called: the test could not build an object. The tool now watches whether a failing test called the function
(`secondwitness/reach.py`). It lists the test apart only if two things hold: what stopped it is an error from making an object of the
package, and the function had not been called. Everything else stays a disagreement.

## Replay on tests already read

```bash
python trials/reach/replay.py
```

The tests written for EOS in that trial were run again with this. The two readers had said for each failing test who is right.
False alarms, by the reading of GPT-6.3 Astra: 9 to 8 sets with the present request, 14 to 14 with
*properties* and 17 to 6 with *types*. No test that either reader had called right about the documentation
was put apart. This shows what the change does to known cases. It was written because of them, so it proves nothing about others.

A first version put apart every failing test that had not called the function. It gave 5, 5 and 5 on the same
tests, and looked better for it. Three reviewers, agents asked to make it hide a real disagreement, then did so in
more than ten ways: a wrong default value, a setter, an overridden method, a result made while the
module loads. The narrower rule was written for that, before anything was run on the two applications below.

## The test: the outline of classes, on applications not used so far

**Applications**, from the list made for the trial before by agents that did not look for mistakes:
[Vibe-Trading](https://github.com/HKUDS/Vibe-Trading) at `47e1b89` (package `agent/src`) and
[open-net-worth](https://github.com/open-net-worth-ai/open-net-worth) at `dcf0a83` (package `backend`).

**Functions.** From each, 40 documented public functions and methods annotated to return a number or an array of numbers, drawn at random with
seed 0, or all if there are fewer.

**Tests, mistakes, readers and counts** as before, with `trials/properties/run.py` and `alarms.py`: two sets for each request and
function by Claude Sonnet 5.6, up to 4 planted mistakes for each function, false alarms read by GPT-6.3 Astra and
GLM-5.4. Both requests are run with the new watch on calls, so tests put apart by it are no
false alarms for either. Where the readers differ I decide, and in doubt against the outline.

**Rule**, on both applications together. The outline is taken into the tool if it catches at least 5 percentage points more, with false
alarms at most 5 points more of the sets; or if false alarms fall by at least 5 points and it catches no less.
Otherwise it is dropped for good.

**The watch itself** is checked on the same runs: every test it puts apart is read by both models, who are asked
who is right as for the others. If both side with the documentation in more than 1 in 50 of these tests, the watch is dropped as well.
