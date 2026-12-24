# Study plan (draft)

**Status: draft of 24 December 2026.** Nothing here is fixed yet, and no result has
been collected. The plan will be frozen, with a date and a tagged commit, before
the first model is asked for a test. Later changes will be listed at the end with
their reasons.

## Question

When an AI assistant writes tests for a scientific function, does hiding the code
from it catch enough extra mistakes to justify the extra checking?

## Mistakes

At least 80, from two sources that are always reported separately.

- **Real: at least 30.** Bugs that public research libraries fixed. Each needs a
  commit that corrected a documented numerical function, the function before and
  after, an input where the two differ, and a source that settles which is right.
- **Planted: 50.** One change each, in functions whose current version is trusted.

Left out: changes to documentation only, to an argument's meaning, or to speed or
rounding; and functions that cannot be run on their own. Every candidate that is
left out is listed with the reason.

A scientific reviewer for the field checks each mistake against an equation or a
published example, and records whether it is realistic. "Correct" means what that
source says, not what the library returns. A mistake the reviewer cannot settle is
dropped before any model sees it.

## What each AI will see

| Condition | Code | Docstring | Told to derive values from the documentation |
|---|---|---|---|
| `undocumented` | yes | no | no |
| `code-visible` | yes | yes | no |
| `informed` | yes | yes | yes |
| `doc-only` | no | yes | yes |

The code shown is always the faulty version. The docstring is the one that shipped
with it, including any mistake it contained.

In the pilot, the `informed` and `doc-only` prompts also differed in a sentence
about the documentation. In the study they will be word for word the same, except
for the code.

Every model runs with its tools off or in a container that holds neither the
library nor this repository. In the pilot, one assistant that kept its tools opened
the library's source.

At least three models, from at least two companies. Each prompt is sent several
times to each model; the number is set before the plan is frozen. Exact model names
and dates are recorded.

## How the tests are judged

Each test runs on the correct version and on the faulty one, with the four verdicts
in the main README. For each set of tests:

- **Caught:** at least one test passes on the correct version and fails on the
  faulty one.
- **False alarm:** at least one test fails on the correct version.
- **Defended:** at least one test passes only on the faulty version.

A set that does not run counts as not caught, and is also reported on its own.
Scoring is one command and uses no model.

## Main comparison

`doc-only` against `informed`, on real mistakes:

1. the difference in the share caught;
2. the difference in the share with a false alarm, which is the price.

Both are reported with 95% intervals from resampling whole functions, because
mistakes in one function are not independent. Everything else is secondary and will
be labelled so.

Results are also split by what the docstring said about the mistake: correct,
silent, or the same mistake. The first 15 real bugs suggest this may matter more
than whether the code is shown. The labels are made by two people before any model
is run.

## What would count against the idea

If `doc-only` does not catch more real mistakes than `informed`, or catches more
only at the price of false alarms that take longer to settle than they are worth,
the report will say so in its first paragraph.

## Known limits

- Bugs found through commit messages are the ones someone noticed and described.
- Models may remember these public libraries, including the fix. Results will be
  split by whether the fix came before each model's training cutoff, where that is
  known.
- Python only, and only functions that can run on their own.

## To settle before freezing

- The number of repeats and the models.
- A fifth condition for bugs whose docstring is silent or wrong: the same as
  `doc-only`, plus the equation from the source the reviewer used. Without it the
  study may only show that docstrings are not enough.
- The reviewers. None is recruited yet.
