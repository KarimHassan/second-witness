# The study

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | what will be tested and how it will be judged. A draft: no result has been collected |
| `bugs.py` | the first 15 candidate real bugs, and what was left out and why |
| `verify.py` | runs each function as it was before and after its fix |

```bash
python study/verify.py CLONES
```

`CLONES` is a folder holding git clones of pvlib-python, fluids, ht, psychrolib
and MetPy. It needs numpy, scipy, pandas and pint, and it runs old code from those
repositories. No model is used.

## What the first 15 show

Each one returns a different result after its fix. For 10 of them the fixed
result also matches a value worked out separately from the library. A script can
check that much. Whether the fixed version is scientifically right is for the
reviewers, and **no reviewer has seen these yet**.

What the docstring said before the fix, about the point that was wrong:

| The docstring | Bugs |
|---|---|
| did not settle it | 9 |
| stated it correctly | 3 |
| contained the same mistake | 3 |

This matters for the whole project. Tests written from a docstring can only catch
a mistake that the docstring settles. In the pilot the mistakes were planted in
the code and the docstrings were left alone, so the documentation was always
right. In these 15 real bugs it usually was not enough, and three times it was
wrong too.

These 15 were found by searching commit messages and picking clear cases by hand.
They are not a random sample, so the table is a warning and not an estimate.

The labels in `bugs.py` were made by one AI model (Claude) that had read the fixes.
A second model (`gpt-6.3-astra`), shown the docstrings and the fixes but not these
labels, agreed on 13 of 15. It called `api520-limit` a repeated mistake, where the
table says silent, and `dlnpws-ip` silent, where the table says correct. No person
has checked them yet.
