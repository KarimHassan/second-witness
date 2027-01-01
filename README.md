# Second Witness

An AI assistant that has read a function can write tests that repeat its
mistakes. The tests pass, and prove nothing.

Second Witness gives an assistant only the function's signature and docstring,
runs the tests it writes against the code, and lists where the two disagree. You
decide which one is wrong. It is for documented numerical functions in Python,
and it runs on your own machine with the assistant you already have.

**To find mistakes, have an assistant read the code instead.** We tried both on [60 real mistakes](https://github.com/KarimHassan/second-witness/blob/main/trials/real-bugs/README.md)
that 34 projects corrected in December 2026. One review by the same model, with the code in front of it, found 70 %. One run
of this tool found 6 %, and nothing that the reviews had missed. Most documentation does not say enough to show the mistake. A review also found all [23 mistakes](https://github.com/KarimHassan/second-witness/blob/main/trials/reported/README.md)
that this tool had led us to in six libraries. No more features are planned. The tool and all its trials stay here for whoever wants to test the idea further.

## Install

Python 3.10 or later, on macOS or Linux. To check your own code, install the tool
in the same environment as that code:

```bash
pip install secondwitness
```

For the worked example and the pilot data you also need a clone, and Python 3.11:

```bash
git clone https://github.com/KarimHassan/second-witness && cd second-witness
```

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install '.[pilot]'
```

`[pilot]` adds the three libraries used below.

## A worked example, in ten minutes

This needs no model. It uses tests saved during the pilot.

**1. Make a faulty copy of a library.** `Q_weir_V_Shen` in
[fluids](https://github.com/CalebBell/fluids) gives the flow of water over a
V-notch weir. The docstring adds a correction `k` to the measured head `h1`.
Change that plus to a minus, in a copy:

```bash
mkdir demo && cp -R "$(python -c 'import fluids, os; print(os.path.dirname(fluids.__file__))')" demo/fluids
```

```bash
sed -i.bak 's/(h1 + k)/(h1 - k)/' demo/fluids/open_flow.py
```

**2. Run tests whose author saw only the docstring.**

```bash
secondwitness witness demo/fluids open_flow Q_weir_V_Shen --tests pilot/gen/test_haiku__doc_only__open_flow_Q_weir_V_Shen.py
```

```text
9 agree, 18 disagree (tests saved in pilot/gen/test_haiku__doc_only__open_flow_Q_weir_V_Shen.py)

  test_matches_equation_at_tabulated_angles[0.05-20]
    assert 0.0001576834513189695 == 0.00020873250...8783 ± 2.1e-07
  ...
```

It also prints which file it checked. The first number is what the code returned. The second is what the test expected.
The saved test file shows how it was calculated.

**3. Settle it.** Open the docstring, find the equation, and compare it with the
code. Here the code is wrong. On your own code it may be the test, or the
documentation. Undo the change and run step 2 again: 27 agree, 0 disagree.

```bash
mv demo/fluids/open_flow.py.bak demo/fluids/open_flow.py
```

**4. Compare with an author who saw the faulty code** and no docstring:

```bash
secondwitness audit pilot/gen/test_haiku__undocumented__weir_sign.py --package fluids --faults weir-sign
```

```text
reference: 3/10 tests pass
mistakes caught: 0/1
  revealing  0
  enforcing  3
  silent     3
  broken     4
  weir-sign              MISSED  enforcing=3 silent=3 broken=4
```

Three of its tests pass only while the mistake is there.

## Three modes

### Witness: is this function right?

```bash
secondwitness witness PATH/TO/PACKAGE MODULE FUNCTION --model claude-haiku-5-5
```

The assistant is a command you already have: `--backend claude` (default),
`codex` or `opencode`. Only `claude` runs with its tools turned off. The other two
start in an empty directory but keep their tools, so they could look the code up.

Two options, from version 0.2.0. They need `--model`.

**`--source FILE`** gives the author a text file with the equation or rule from the
paper or standard as well. Copy it from the source, not from the code. With it, the
function does not need a docstring.

**`--gaps`** also lists what the documentation seems to state wrongly, and then what
it leaves open. Part of what it printed for `Nu_Yamagata` in ht 1.2.0:

```text
The author thinks this is stated wrongly. Check it first:
  - the leading constant is stated as 0.0138, I would expect 0.0135, because that is
    the value I recall for Yamagata et al. (1972); check the paper, since these tests
    and the docstring example follow 0.0138.

The author said this is not settled by what it was given:
  - only some of the correction inputs may be supplied (e.g. T_b, T_w, T_pc without
    Cp_avg, Cp_b or Pr_pc); should the function then return the uncorrected value or
    reject the call?
```

These come from a model's memory, so check them against the source. On 20 functions
drawn at random, 12 of 18 suspicions were right, all about the documentation and most
about its wording ([trials/gaps-20](trials/gaps-20/README.md)). Version 0.2.0 printed
both kinds in one list.

**This runs code written by a model, on your machine, as soon as it is written.** From
version 0.9.0 that code, and the function it calls, runs protected: it cannot open a
connection, start another program, or write, move or delete anything outside a temporary
folder. A test that tries is stopped, and is listed apart from the disagreements. If a function needs
one of these, `--unprotected` lifts all of them. The home folder is an empty one, so a function that reads
a file of yours there will not find it.

The protection watches what Python does, so a library written in C can get around it. On
macOS the system's own sandbox is added, which holds for that too, unless the tool already
runs inside another sandbox. The tests can still read your files. This guards against accidents: use
a container for code you do not trust. The saved tests of two libraries, 165 files, gave the same
results with it and without.

### Check: the functions you have just changed

From version 0.6.0; this describes 0.12.0. In a git repository, before you commit:

```bash
secondwitness check --model claude-sonnet-5-6
```

It finds the public, documented functions and methods that differ from the last commit, or that use
something in the same file that does, and runs witness mode with `--gaps` on each. `--list`
shows them and the number of calls without calling a model, and `--since main` covers a
whole branch. For code that did not change, name it:

```bash
secondwitness check mypackage/metrics.py --all
```

```bash
secondwitness check mypackage/metrics.py::sharpe_ratio
```

`FILE.py::Class` and `FILE.py::Class.method` work too, and `witness` takes `Class.method`. For a
method the author sees the class from outside: its documentation, its `__init__` or its fields, and
the first line on each other public method. If a function takes or returns objects of the package's own
classes, it sees in the same way how those are made. No code is shown.

A test that cannot make such an object is shown in a line of its own, "could not make the X to call the
function with", because it most likely says nothing about the function. It can be settled like any other point.
If all tests stop at a database or connection that is not there, that is one line too, and the function counts as not
checked. A model that reads the failing tests once more, without the code, was tried and dropped: it found a third of the
wrong ones ([trials/review](trials/review/README.md)).

Disagreements come first, then what looks wrong in the documentation. What the documentation
leaves open is only counted, and `--questions` shows it. It stops before the first call if more than 10 are needed (`--most`).

The author sees only the signature and the documentation, so its tests stay good while you
work on the code. They are saved in `.secondwitness`, and a second `secondwitness check`
runs them again **without a model** until the signature or the documentation changes. The
model is remembered.

Each point has a code in brackets. If it is not a mistake, put it away:

```bash
secondwitness settle 0cd7f11d --why "daylight is counted per half day here"
```

A settled disagreement comes back when the function, or what it uses in its file, changes. A
settled remark on the documentation comes back when that or the signature does. `settle --list` shows them, and
`--undo` brings one back. Commit `.secondwitness` if others should share the tests and the
decisions.

**On every pull request, without a model or a key.** With `.secondwitness` committed, `--saved`
runs the tests there are and never calls a model. It fails when the code of a changed function
stops agreeing with them, and names the changed functions that have none. As a GitHub workflow:

```yaml
name: second witness
on: pull_request
permissions:
  contents: read
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip install . secondwitness
      - run: secondwitness check --saved --since origin/${{ github.base_ref }}
```

Replace `pip install .` with whatever installs your project. The files in the pull request are
the ones checked, not an installed copy.

We tried it on a copy of pyet 1.5.0 with one mistake put into each of two functions, half
the daylight hours and a humidity correction with its sign turned round. Both were found,
in one run of 26 seconds. With both put right, the saved tests ran again without a model
and left one disagreement: the documentation of `daylight_hours` promises a pandas Series and the code
returns an array. That shows the command works, not how often it finds a mistake.

[A trial on an application](trials/app-freqtrade/README.md), the 19 documented functions of
freqtrade's `data/metrics.py`, shaped 0.7.0. Four functions disagreed with their tests, and
in all four the code does something its documentation does not say. One is a p-value that
comes out near 0 where the documentation promises 1.

[How much it misses](trials/planted/README.md) was measured on the same application. Of 40
functions drawn at random, 37 could be checked. A script then planted small mistakes: 46 of the 52 that
two other models agreed were against the documentation were caught (88 %), and few of those the
documentation does not rule out. Clear documentation is what the tool lives on.

On a second application, [an energy planner](trials/properties/README.md), it did much worse: 31 % of all
planted mistakes, against 60 % on the first. Many functions there take large objects
that cannot be built from the signature and the documentation. Showing the author how the package's own objects are made is meant to help
with that. In [a trial on two more applications](trials/reach/README.md) it passed its rule by the narrowest margin.
The same trial shows what to expect: 44 to 47 % of the planted mistakes were caught, and about one set of tests in five
had a false alarm. Expect most from functions that take numbers, arrays and tables.

The tests use ordinary numbers. A result that goes wrong only when it is very small or very large is nearly always missed: 5 of 184 such
planted mistakes were caught in [a trial](trials/extremes/README.md). Asking for such numbers caught 156 of them, but
gave more false alarms than its rule allowed and found no further real mistake in two libraries, so it was not taken in.

It does not see async functions, functions without documentation, methods of a class whose
`__init__` is outside the package, or a change in another file. A method that needs a database or a
service will only raise errors.
`scan` covers plain functions only. It asks once per function, and `scan` asks three times: one run misses
things that another names.

### Scan: many functions at once

From version 0.4.0. See what a scan would cover and what it would cost, without calling a
model, then run it:

```bash
secondwitness scan PATH/TO/PACKAGE --list
```

```bash
secondwitness scan PATH/TO/PACKAGE --draw 10 --model claude-haiku-5-5
```

`--draw N` takes N functions at random and `--all` takes every one. `--match ".. math"`
keeps those whose documentation contains that text. Each function is checked three times
with `--gaps` (`--runs` changes that), because one run is not enough: of 30 points named
in [a trial](trials/wording-15/README.md), 13 came back in all three runs. Everything is
saved in `witness_scan`, with `report.md` on top. Give the same command again to go on
after a stop.

From version 0.5.0 the report shows each remark once, with the number of runs that made
it. On 25 functions drawn at random, 19 of the 22 points named in all three runs were
right, and 7 of the 15 named only once ([trials/repeats](trials/repeats/README.md)).

From 0.5.1 a test that is itself wrong Python, such as a helper called with an argument it
does not take, is listed apart and not counted as a disagreement. From 0.5.2 a remark made of three
or more functions stands in one place, "Said of several functions", because one correction
may settle them all. The groups are made by shared words and miss some. A method that
found more also joined too many different points, so it was dropped
([trials/across](trials/across/README.md)).

The report does not say which remarks change a result and which are only wording. Having
a model sort them put 4 of 27 that matter among the wording, so that was dropped as well
([trials/sorting](trials/sorting/README.md)).

The tests call the functions for real, protected as said above. Functions that write files or
use the network give little, so scan one module's file, or use `--match`.

[The first scan](trials/scan-windpowerlib/README.md), of windpowerlib, found an equation
printed with a product where the cited paper has a sum.
[The second](trials/scan-pyet/README.md), of pyet, named seven faults that other people had
reported since October, each in three of three runs, and some that nobody had.
[The third](trials/scan-scores/README.md), of scores, found six places where the code does
not do what its documentation says.
[The fourth](trials/scan-scikit-rf/README.md), of scikit-rf, found active impedances that break
Kirchhoff's laws and two more silent mistakes, now reported.
[The fifth](trials/scan-gstools/README.md), of GSTools, ended in three reports of silent mistakes. They were found by the
agents who read the code around the disagreements, not by the tests.

#### A wrong docstring, and what the two options did with it

While trying them out we met what looks like a real mistake in fluids 1.3.1, in the
function from the worked example. The paper it cites
([Shen, 1981](https://pubs.usgs.gov/wsp/1617b/report.pdf), equation 6, page B7) has

    Q = C (8/15) sqrt(2 g) tan(theta/2) (h + k)^(5/2)

and the function leaves out `(8/15) sqrt(2)`, so its flows are 33% too high. The
docstring leaves it out too, so tests written from the docstring all pass. Nine runs
with three models gave no disagreement. This is what each option added:

- `--gaps` named the missing factor in 3 of 3 runs with `claude-opus-5-6`, 3 of 3
  with `claude-sonnet-5-6` and 0 of 3 with `claude-haiku-5-5`.
- `--source` with the paper's equation gave disagreements with all three models, one
  run each. The same tests all pass on a copy with the factor put back.

One function is an example, not a success rate. We have not checked the second
source it cites. We
[reported it](https://github.com/CalebBell/fluids/issues/117) on 24 December 2026, and
the library's authors have not confirmed it yet. From a clone,
without a model, this gives 8 agree, 9 disagree:

```bash
secondwitness witness "$(python -c 'import fluids, os; print(os.path.dirname(fluids.__file__))')" open_flow Q_weir_V_Shen --tests examples/test_weir_from_source.py
```

#### 40 functions drawn at random

One run each on 20 functions of fluids and 20 of ht gave 29 alarms. Checked against
published sources by an AI model, 20 were real, 2 false and 7 could not be settled.
Eight of the real ones give wrong numbers for ordinary inputs. No person has checked
them and the authors have not confirmed them. The rules were fixed before the runs:
[trials/scan-40](trials/scan-40/README.md).

### Audit: would these tests notice a mistake? (experimental)

```bash
secondwitness audit TESTFILE --package fluids
```

Audit plants a mistake in a copy of a library and runs your tests on the original
and on the copy.

| On correct code | On faulty code | Verdict | Meaning |
|---|---|---|---|
| pass | fail | revealing | the test caught the mistake |
| fail | pass | enforcing | the test endorses the mistake |
| pass | pass | silent | says nothing about this mistake |
| fail | fail | broken | disagrees with both versions |

A test whose fixture fails counts as failing.

It knows only the 24 mistakes of the pilot, in pvlib 0.16.2, fluids 1.3.1 and
psychrolib 2.5.0. `secondwitness audit --list` shows them. It cannot audit other
code yet.

## For coding assistants

`secondwitness instructions` prints a short file that tells an assistant how to
run the tool and what it must leave to you. For Claude Code:

```bash
mkdir -p .claude/skills/second-witness && secondwitness instructions > .claude/skills/second-witness/SKILL.md
```

For others, add it to the file they read, such as `AGENTS.md`.

## What the tool does not do

- It does not prove a function correct. No disagreement means only that these
  tests found nothing.
- It does not decide who is right, and it does not save your decision.
- It cannot work without documentation or a source, and it refuses to try. If the
  docstring is wrong and you give no source, the tests will be wrong with it.
- It does not stop a model remembering a public library's code.
- It handles top-level functions only, not methods. It does not open the paper a
  docstring cites: you copy the equation out with `--source`.
- It does not handle packages that must be compiled in place.
- It does not isolate the tests it runs.
- It is not tested on Windows.

## Pilot, 24 December 2026

24 seeded faults in 20 functions from pvlib 0.16.2, fluids 1.3.1 and psychrolib
2.5.0. Two models: `gpt-6.3-astra` (medium effort) and `claude-haiku-5-5`. One
sample per cell. A fault is missed when no test in the file reveals it.

| What the test author saw | Faults missed | Caught, with no test failing on correct code | Files with a test that fails on correct code |
|---|---|---|---|
| faulty code, docstring removed (`undocumented`) | 12 of 48 | 29 of 48 | 19 of 48 |
| faulty code and docstring (`code-visible`) | 3 of 48 | 39 of 48 | 9 of 48 |
| the same, told to derive values from the docstring (`informed`) | 1 of 47 | 35 of 47 | 12 of 47 |
| docstring only (`doc-only`) | 0 of 48 | 32 of 48 | 13 of 40 |

Every one of the 16 misses had at least one test that passes only on the faulty
code. They involve 8 distinct faults. `informed` against `doc-only` is the
closest pair: the same instruction, with and without the code. There the gap is 1
to 0, too small to say that hiding the code helps. The pair is not perfectly
matched. The `doc-only` prompt also says that the documentation states the
equation, and that the code is being withheld.

One `informed` file had a syntax error and was not scored.

### Reproduce this table

From a clone, with `[pilot]` installed. It uses the saved test files and no model,
and takes a few minutes:

```bash
secondwitness pilot --check pilot/results.json
```

[pilot/README.md](https://github.com/KarimHassan/second-witness/blob/main/pilot/README.md) says what each saved file is.

### What the pilot does not show

- The faults were written by us. They are not a sample of real bugs.
- One sample per cell, two models, three libraries. The counts are small.
- `undocumented` was added after the first results showed few misses when the
  documentation was present. It was not planned in advance.
- These are public libraries, so models may remember the right equations. Private
  research code would not have that help.
- "Correct" means the released version. Its answers were not checked separately, and
  one of the 20 functions, `Q_weir_V_Shen`, now looks wrong itself (see above).
- Seven of the 20 docstrings contain a worked numerical example.
- An enforcing test can be an accident: one expects zero where the correct code
  divides by zero and the faulty code happens to return zero.
- Codex ran in an empty directory with a read-only sandbox, not with tools
  removed. None of its 92 logs shows it running a command.
- A `doc-only` file is written once per function and scored against each of its
  faults, so those 48 cells come from 40 files.
- Without documentation some faults cannot be known to be faults. In
  `sound-molar` the faulty code is right if molar mass is in kg/mol. The finding
  is that the tests pass anyway, not that the model should have known.
- A test that fails on correct code is not always the model's error. Several
  exposed limits the documentation does not mention, such as psychrolib raising
  every humidity ratio to at least 1e-7.
- `glm-5.4` was started as a second model and dropped at a rate limit after two
  files. It is not in the table.
- A first batch was discarded because the model could have reached the fault list
  from its working directory.

## What comes next

The pilot used planted mistakes. The next step is real ones, from the public
histories of research libraries. The
[draft study plan and 31 candidate bugs](https://github.com/KarimHassan/second-witness/tree/main/study)
are in `study/`. No results have been collected. [A trial on other real mistakes](https://github.com/KarimHassan/second-witness/blob/main/trials/real-bugs/README.md)
asked a different question, whether the tool adds to a review of the code. It did not.

## Run the project's own tests

```bash
pytest
```

They call no model and need no network.

## Licence

MIT. The files in `pilot/` quote documentation and code from pvlib, fluids and
psychrolib, which keep their own licences: see
[THIRD_PARTY_LICENSES.md](https://github.com/KarimHassan/second-witness/blob/main/THIRD_PARTY_LICENSES.md).
