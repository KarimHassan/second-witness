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
