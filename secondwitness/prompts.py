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
Some of what a caller needs may not be settled by what you were given: a unit, a
sign or direction convention, a limit, a special case, or the value of a constant.
Two statements may contradict each other. An equation or a constant may look wrong
for the method or the source it names. Do not guess, and do not write a test
that depends on a guess. After the last test, write one line for each such point,
at most five, the most important first, in exactly this form:

# NOT SETTLED: the point, and the question its author should answer

List only points that change the number returned for an input a caller could
reasonably pass. Leave out inputs that make no sense, such as a negative length.
Where something looks wrong, say what you would expect instead. If there are none, write no such line.
"""


def witness_prompt(doc, source="", gaps=False, **names):
    """With neither option this is the pilot's doc-only prompt, word for word."""
    if not source:
        text = PROMPTS["doc-only"]
    else:
        text = (UNSEEN if doc.strip() else SOURCE_ONLY) + SOURCE + DERIVE_SOURCE
    return (text + (GAPS if gaps else "")).format(doc=doc, source=source.strip(), **names)
