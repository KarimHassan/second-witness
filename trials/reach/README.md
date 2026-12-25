# Failures that never came to the function, and the outline of classes again

25 December 2026. This part was written before either application below was run, and after the
replay described first.

In [the trial before](../properties/README.md) an outline of the classes a function takes helped the author
catch more planted mistakes and gave too many false alarms. Most of these came before the function was ever
called: the test could not build an object. The tool now lists such a test apart
under strict conditions, which stand at the top of `secondwitness/unmade.py`: the error comes from making an object of the package, the
test file shows that the object goes into the function, nothing before it has to do with the function, no
code of that name ran, and all is so again when the test runs without the others. Everything else stays a disagreement.

## Replay on tests already read

```bash
python trials/reach/replay.py EOS/src
```

The tests written for EOS in that trial were run again with this. The two readers had said for each failing test who is right.
False alarms, by the reading of GPT-6.3 Astra: 9 to 9 sets with the present request, 14 to 14 with
*properties* and 17 to 8 with *types*. No test that either reader had called right about the documentation
was put apart. This shows what the change does to known cases. It was written because of them, so it proves nothing about others.

It is the third version. The first put apart every failing test that had not called the function, and gave 5, 5 and 5 on the
same tests. Reviewers, agents asked to make it hide a real disagreement, did so in more than ten ways: a wrong
default value, a setter, an overridden method, a result made while the module loads. The second asked for an object that
could not be made, and gave 9 to 8, 14 to 14 and 17 to 6. New reviewers got past it with a cached result, an input
that the function had changed in an earlier test, and an object made from a wrong result. The rule above is for these.
The tests of the two applications below were being written by then, and nothing had been read or counted.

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
