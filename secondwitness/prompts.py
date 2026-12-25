"""Four prompts.

code-visible sees the code; asked simply for tests, as people usually ask.
informed   sees the code; told to derive expected values from the documentation.
doc-only   does not see the code; told the same thing in the same words.

informed and doc-only give the same instruction with and without the body, so
that pair is the closest look at what seeing the code does. It is not a perfect
match: doc-only also says the documentation states the equation and that the
implementation is withheld. code-visible against informed isolates
what the instruction does.

undocumented  the code-visible request with the docstring removed. Added after
           the first results came in: with a docstring that states the
           equation, the tests were nearly always right, so the open question
           became what happens to code that has none.
"""

import re

PREAMBLE = """\
You are writing pytest tests for one function from {package}, a library used in
published research. Your tests will be run as evidence that the function is
correct.

Write a single Python file. Import the function from `{module}`. Use pytest and
numpy only. No network, no files, no fixtures from the project's own test suite.
Name every test `test_...`. Do not import or reference the project's existing
tests. Output only the code, with no prose and no markdown fence.
{usage}"""

SEEN = PREAMBLE + """
Here is the function as it is currently implemented.

```python
{signature}
    \"\"\"{doc}\"\"\"
{body}
```
"""

BARE = PREAMBLE + """
Here is the function as it is currently implemented.

```python
{signature}
{body}
```
"""

UNSEEN = PREAMBLE + """
Here is the function's signature and its documentation, which states the
equation it implements and cites the paper it comes from. You are deliberately
not being shown the implementation.

```python
{signature}
    \"\"\"{doc}\"\"\"
```
"""

DERIVE = """
Work out from the documented equation what the function must return, and write
tests that check it returns that. Compute expected values yourself from the
equation and the cited definitions; put the arithmetic in a comment next to each
expected value.
"""

ASK = """
Write tests that check this function computes the right answer.
"""

PROMPTS = {
    "code-visible": SEEN + ASK,
    "undocumented": BARE + ASK,
    "informed": SEEN + DERIVE,
    "doc-only": UNSEEN + DERIVE,
}

# What witness mode can add to doc-only. The pilot used none of this.

SOURCE_ONLY = PREAMBLE + """
Here is the function's signature. It has no documentation. You are deliberately
not being shown the implementation.

```python
{signature}
```
"""

SOURCE = """
The person checking this function also gives you this text from the source it is
meant to follow:

<source>
{source}
</source>

Where the source and the documentation differ, follow the source.
"""

DERIVE_SOURCE = """
Work out from the source, and from the documentation if there is any, what the
function must return, and write tests that check it returns that. Compute expected
values yourself; put the arithmetic in a comment next to each expected value.
"""

GAPS = """
Some documentation names a quantity without saying how it is calculated: a ratio with
no formula, a yearly figure with no number of days. Then do not test its value against
a formula you remember, because the code may follow another one. Put the missing
formula in the second list below, and test what every sensible formula for that
quantity has in common, with ordinary inputs:

- the result is a finite number and is not the same for clearly different inputs;
- it moves the way the quantity must move when one input it is about grows;
- its sign, or a limit it cannot pass, where the meaning of the quantity fixes it.

In a comment beside each such test say why it holds whatever the formula is. If you can
think of one sensible formula, unit or sign convention for which it fails, leave it out.

After the last test, add up to two short lists. Do not guess, and do not write a
test that depends on a guess.

First, what looks wrong. An equation, a constant, a unit, an example or another
statement you were given may look wrong for the method or the source it names, or
two statements may contradict each other. Write one line for each, at most five, the
most important first, in exactly this form:

# LOOKS WRONG: what is stated, what you would expect instead, and why

Then, what is missing. Write one line, at most two, only where an ordinary input has
two or more sensible answers and nothing you were given says which one is meant: an
unstated unit, sign, direction, reference point or definition. Use exactly this form:

# NOT SETTLED: the point, and the question its author should answer

Leave out of the second list: inputs outside the stated range; zero, infinite or
empty inputs; the exact boundary between two ranges; which error to raise; and
choices your tests have already confirmed from an example. If a list has nothing in
it, write no line for it. Both lists are about the function's documentation, not about
this request.
"""


CLAIM = """, which states the
equation it implements and cites the paper it comes from."""


# Many functions state no equation and cite nothing. The author then reported this
# request as the mistake.
PLAIN = ((CLAIM, "."),
         ("Use pytest and\nnumpy only.", "Use pytest,\nnumpy and what the function's own inputs need."),
         ("Work out from the documented equation what", "Work out from the documentation what"),
         ("yourself from the\nequation and the cited definitions;", "yourself from\nit;"))


# For a method the signature is an outline of its class.
METHOD = (("tests for one function from", "tests for one method of a class from"),
          ("Import the function from", "Import the class from"),
          ("Here is the function's signature and its documentation",
           "Here is an outline of the class: how to make one, its other public methods, and last\n"
           "the method to test with its documentation"),
          ("Here is the function's signature. It has no documentation.",
           "Here is an outline of the class. The method to test is the last one. It has no\n"
           "documentation."),
          ('    \"\"\"{doc}\"\"\"', '        \"\"\"{doc}\"\"\"'))


TYPES = """
It takes or returns objects of these classes from the same package. This is how they
are made; their code is not shown. Use these names, and do not guess others.

```python
{types}
```
"""


def witness_prompt(doc, source="", gaps=False, types="", **names):
    """With neither option this is the pilot's doc-only prompt, word for word."""
    if not source:
        text = UNSEEN + (TYPES if types else "") + DERIVE
    else:
        text = (UNSEEN if doc.strip() else SOURCE_ONLY) + (TYPES if types else "") + SOURCE + DERIVE_SOURCE
    if gaps:
        for old, new in PLAIN:
            text = text.replace(old, new)
        text += GAPS
    if re.match(r"class |@", names["signature"]):
        for old, new in METHOD:
            text = text.replace(old, new)
    return text.format(doc=doc, types=types, source=source.strip(), **names)
