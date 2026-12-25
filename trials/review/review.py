"""A second reading of tests, against the documentation and without the code.

The reviewer is not told that the tests failed, or what the code returned. From that it
could talk itself into siding with the code, which may be the one that is wrong.
"""

import json
import re

ASK = """\
Below are the signature and documentation of a Python function from {package}, and tests that
someone wrote from these alone, without seeing the code. If one of the tests fails, a person
will spend time finding out whether the code is wrong. Read the listed tests critically
before that. You are deliberately not being shown the implementation.

```python
{signature}
    \"\"\"{doc}\"\"\"
```
{types}
The tests:

```python
{tests}
```

Say for each of the listed tests one of these:

backed: the documentation, the name or the signature says what the test expects, and the test
is written correctly. If it failed, something would be wrong with the code or the documentation.
unstated: the test expects a value, a name, a type, an error or a behaviour that is not said
anywhere above. Correct code could do otherwise. A reasonable guess is still a guess: this
is the word when the test relies on how an array is laid out, in which order or unit values
come, what a field is called or which wording is understood, and nothing above says so.
wrong: the test is itself mistaken: a slip in its arithmetic, an object made or a call written
in a way that what is said above does not support, a tolerance too tight for what is said, or
a misreading of the documentation.

Work through the arithmetic of each test yourself. If a test expects several things, one that
is not backed is enough for "unstated" or "wrong". Judge by reading: do not run code, open
files or use any tool.

Answer with JSON only: an object that gives every listed test a pair, the word and the reason
in at most 20 words, such as {{"test_a": ["backed", "the equation gives 12 for these inputs"]}}.

The tests to judge: {names}
"""
TYPES = """
It takes or returns objects of these classes from the same package:

```python
{types}
```
"""
WORDS = ("backed", "unstated", "wrong")


def request(package, signature, doc, types, tests, names):
    return ASK.format(package=package, signature=signature, doc=doc, tests=tests.strip(),
                      types=TYPES.format(types=types) if types else "", names=", ".join(names))


def answer(text, names):
    """{test: (word, reason)} for all the tests asked about, or None if the answer is unusable."""
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            said, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            continue
        if (isinstance(said, dict) and set(said) >= set(names)
                and all(isinstance(said[n], list) and len(said[n]) == 2 and said[n][0] in WORDS for n in names)):
            return {n: (said[n][0], str(said[n][1])) for n in names}
    return None
