# The study

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | what will be tested and how it will be judged. A draft: no result has been collected |
| `bugs.py` | 31 candidate real bugs, and what was left out and why |
| `verify.py` | runs each function as it was before and after its fix |
| [review-form.docx](review-form.docx) | the form for scientific reviewers, by field. Not filled in by anyone yet |
| `review.py` | writes that form from `bugs.py` |

```bash
python study/verify.py CLONES
```

`CLONES` is a folder holding a git clone of each repository named in `bugs.py`, 15
in all. It needs numpy, scipy, pandas and pint, and it runs old code from those
repositories. No model is used.

## What the 31 show

Each one gives a different outcome after its fix. In 29 the old version returned a
wrong value; in the other two (`api520-limit`, `heat-index-dry`) it stopped with an
error. For 22 of them the fixed result also matches a value worked out separately
from the library. A script can check that much. Whether the fixed version is
scientifically right is for the reviewers, and **no reviewer has seen these yet**.

Some functions run with small stand-ins for the parts of the library they call.
The stand-ins are in `bugs.py`.

What the docstring said before the fix, about the point that was wrong:

| The docstring | Bugs |
|---|---|
| did not settle it | 16 |
| stated it correctly | 8 |
| contained the same mistake | 5 |
| was right in its text and wrong in an example | 2 |

This matters for the whole project. Tests written from a docstring can only catch
a mistake that the docstring settles. In the pilot the mistakes were planted in
the code and the docstrings were left alone, so the documentation was always
right. In these real bugs it was enough 8 times in 31. In 6 of them an example
in the docstring showed the wrong number that the code produced, so a test copied
from it would have protected the mistake.

These were found by searching commit messages and picking clear cases by hand.
They are not a random sample, so the table is a warning and not an estimate.

The labels in `bugs.py` were made by one AI model (Claude) that had read the fixes.
A second model (`gpt-6.3-astra`), shown the docstrings and the code changes but not
these labels, agreed on 27 of 31. It differed on:

| Bug | Here | Second model |
|---|---|---|
| `api520-limit` | silent | repeats |
| `dlnpws-ip` | correct | silent |
| `air-co2-ppm` | repeats | mixed |
| `supercooled-gibbs` | silent | correct |

Seven of the labels here were settled only after its answers had arrived. On the
other 24 it agreed on 21. No person has checked any of them yet.
