# A second reading of the tests that fail, without the code

25 December 2026. This part was written before the request to the reviewer, and before any
review.

In the [trial before](../reach/README.md) about one set of tests in five gave a false alarm, and more than half of
those held a test that is itself wrong. Here a model reads each failing test against the documentation before
a person does. It does not see the code, nor what the code returned, nor that the test failed: from these it could talk itself
into siding with the code, which may be wrong. What it says is shown beside the disagreement. Nothing is hidden.

**Material.** The failing tests of the two trials before. For each GPT-6.3 Astra and GLM-5.4 had said who is right,
with the code in front of them: the documentation backs the test ("right"), or the test expects something
unstated, or the test is itself wrong (both "false"). A test counts where the two readers agree on right or
false. Tests that the tool puts apart because an object could not be made are left out where it did so in those trials.

- *For wording the request*: the 62 sets on EOS from [trials/properties](../properties/README.md).
- *For the test*: the 119 sets on Vibe-Trading and open-net-worth from [trials/reach](../reach/README.md). I had read 7 of them.

**Method.** One call for each set, to Claude Sonnet 5.6, the model that wrote the tests. It gets what the author got (signature, documentation, the outline
of classes), the test file, and the names of the tests to review, and says for each whether the documentation backs it.
A test that it does not back is marked doubtful.

**Measure.** For each set, the share of its right tests marked doubtful, and the share of its false tests marked
doubtful; then the mean of each over the sets that have such tests, so that a set with thirty tests counts no more than one with one.

**Rule.** The request may be changed after seeing EOS and not after seeing the other two. It is run once on these, and goes into the tool only if there

1. at most 10 % of the right tests are marked doubtful, and
2. at least 50 % of the false tests are.

Both are reported with intervals, drawn again by function.

## The request, settled on EOS before the test

The first request marked 45 % of the false tests and none of the right ones. The reviewer often called a guess
reasonable, such as one row for each inverter, and backed it. One sentence was added, that a reasonable guess is still a guess.

| On EOS, mean over sets | First request | Second, kept |
|---|---|---|
| right tests marked doubtful | 0 % (7 sets, 8 tests) | 0 % |
| false tests marked doubtful | 45.5 % (38 sets, 296 tests) | 61.4 % |

Eight right tests are too few to say much about the first line. The request is in `secondwitness/review.py`.

## Result: not kept

```bash
python trials/review/run.py count new CLONES trials/review/results/new.json
```

| On Vibe-Trading and open-net-worth, mean over sets | | Limit |
|---|---|---|
| right tests marked doubtful | 3.6 % (95 % interval 0 to 13.8), 28 sets | at most 10 % |
| **false tests marked doubtful** | **32.4 %** (18.8 to 48.9), 75 sets | at least 50 % |

The second condition failed, so the tool does not get a reviewer. It ran on 108 of the 119 sets: in 11 no failing test was left to judge.
The request and the scripts stay here.

**Why it missed so many.** 232 of the 356 false tests were not marked. For 153 of these the function has no passing test at all and all
of its failures are errors, most often a database without tables. The documentation backs such a test. What
is missing cannot be read from it, and a second reading of the documentation cannot find it.

## What came of it

`stopped.py` looks at that without a model. In 54 sets no test passed and every failure was an error. 53 were false alarms, on one the readers
differed, and none was right. So a rule was written that put all such sets in one line, "needs a set-up or never works".
It was wrong, and two checks showed it before it was released:

- In the earlier scan of windpowerlib it would have taken in `smooth_power_curve`, where every run had 8 to 12 tests that all stop
  because a documented input is refused. That is a real mistake, [reported](https://github.com/wind-python/windpowerlib/issues/151), and
  the first of our reports that somebody took up.
- Two reviewers, agents with the change and nothing else, reproduced the same with a documented key that is not returned, a documented argument
  that is refused, and more.

What is kept is narrow: all tests of the file stopped with one and the same error, and it is a missing database or connection
(`OperationalError` or `ConnectionError`). They are shown in one line. This holds for 29 of the 113 false-alarm sets on all three
applications and for no right one. It was chosen from these sets, so the numbers say what it does here and not how
it does elsewhere.
