# The study

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | what will be tested and how it will be judged. A draft: no result has been collected |
| `bugs.py` | 31 candidate real bugs, and what was left out and why |
| `verify.py` | runs each function as it was before and after its fix |
| [review-form.docx](review-form.docx) | the form for scientific reviewers, by field. Not filled in by anyone yet |
| [ai-review.json](ai-review.json) | the same form filled in by two AI models. Not a human review |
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
scientifically right is for the reviewers, and **no
human reviewer has seen these yet**. Two AI models have, see below.

Some functions run with small stand-ins for the parts of the library they call.
The stand-ins are in `bugs.py`.

What the docstring said before the fix, about the point that was wrong:

| The docstring | Bugs |
|---|---|
| did not settle it | 16 |
| stated it correctly | 8 |
| contained the same mistake | 4 |
| was right in its text and wrong in an example | 3 |

This matters for the whole project. Tests written from a docstring can only catch
a mistake that the docstring settles. In the pilot the mistakes were planted in
the code and the docstrings were left alone, so the documentation was always
right. In these real bugs it was enough 8 times in 31. In 6 of them an example
in the docstring showed the wrong number that the code produced, so a test copied
from it would have protected the mistake.

These were found by searching commit messages and picking clear cases by hand.
They are not a random sample, so the table is a warning and not an estimate.

The labels in `bugs.py` were made by one AI model (Claude) that had read the fixes.
No person has checked them.

## What two AI reviewers said

`gpt-6.3-astra` and `glm-5.4` each filled in the review form separately, with web
search. Neither saw the other's answers or our labels. Both said the version after
the fix is the right one in 31 of 31. Astra says it opened a source for all 31, GLM
for 28; for the other 3 it answered from memory. We did not check each citation.

This does not replace the human review. AI models can share the same mistake, and
the form shows which result came after the fix.

On what the docstring said, each agreed with our labels on 25 of 31. Where both gave
the same answer against ours, we changed the label: `dlnpws-ip` to silent,
`supercooled-gibbs` to correct, `air-co2-ppm` to mixed. The table above has the new
labels. An earlier check by Astra had already led us to settle seven others, so the
labels are not independent of these models. Five remain in dispute:

| Bug | Here | Astra | GLM |
|---|---|---|---|
| `hsu-pm25` | silent | correct | silent |
| `pvwatts-ac-zero` | silent | repeats | silent |
| `api520-limit` | silent | repeats | mixed |
| `heat-index-dry` | silent | silent | correct |
| `pupil-log` | repeats | repeats | mixed |

Both also noted that the fix in `rms-spectrum` is only approximate for some inputs.
Two inputs in the form were outside the range their source covers (`popiel-32`,
`api520-limit`). They were changed after the reviews, so the reviews saw the old ones.
