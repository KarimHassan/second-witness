---
name: second-witness
description: Check a documented numerical Python function against tests written by an assistant that never saw the code. Use when asked whether a scientific function is correct, or before counting AI-written tests of it as evidence, or after changing documented numerical functions in a git repository.
---

# Second Witness

If you have read a function's code, tests you write for it can repeat its
mistakes. This tool gives another assistant only the signature and the
docstring, runs the tests it writes, and lists where they and the code disagree.

## Run it

```bash
secondwitness witness PATH/TO/PACKAGE MODULE FUNCTION --model MODEL
```

- `PATH/TO/PACKAGE` is the package directory, or the `.py` file of a one-file
  package. `MODULE` is the module inside it, or `""` for a one-file package.
- `--backend` is `claude` (default), `codex` or `opencode`: whichever command
  the user already has. Ask which model to use if you do not know. Only
  `claude` runs with its tools turned off. The other two could open the code, so
  tell the user that when you use them.
- `--usage "..."` passes one line a caller must know, such as a unit system.
  Never use it to describe the code.
- `--source FILE` gives the author a text file with the equation or rule from the
  paper or standard as well. Use it when the docstring is thin, missing or in
  doubt. The text must come from the source itself: ask the user for it, or copy it
  from the document and cite the page. Never write it from the code or from memory.
- `--gaps` also lists what the documentation seems to state wrongly, and what it
  leaves open.
- The run calls a model on the user's account and then executes the tests it
  wrote. Tell the user both before the first run.
- The tests run without a network or other programs, and write only to a temporary folder.
  `--unprotected` lifts this. Never add it unless the user agrees, after you have named what the
  function would really do.
- Tests are saved in `witness_tests.py`, or where `--keep` says, replacing any
  earlier file. Run them again without a model with `--tests FILE` in place of
  `--model`.

After changing code in a git repository, use `secondwitness check --list`, tell the user how
many calls it would make, then `secondwitness check --model MODEL`. It checks the
documented functions and methods that changed. Its tests are saved in `.secondwitness` and run again without a
model while the signature and documentation stay the same, so run it again after a fix.
`check FILE.py::FUNCTION`, `FILE.py::Class.method` and `check FILE.py --all` cover code that did not change, and
`--questions` adds what the documentation leaves open. `secondwitness settle ID --why "..."` puts a point away. Do that only when the user has
decided it is not a mistake, with their reason.

To check many functions, run `secondwitness scan PATH/TO/PACKAGE --list` first. It calls
no model and prints how many calls a scan would make. Tell the user that number and
agree on `--draw N` or `--all`, and on `--match TEXT`, before you start. Read
`report.md` from the top. Each remark carries the number of runs that made it. Check the
ones made in every run first, and settle a group under "Said of several functions" once. Those
groups are incomplete: look for the same remark under other functions too.

Exit status 0 means no disagreement. 1 means at least one, or that the run
failed: read the message.

## Report the result

1. Show every disagreement: what the code returned, what the test expected, and
   the arithmetic in the comment beside that value in the saved file.
2. Say which of the three could be wrong: the code, the test, or the
   documentation. Give your reading as an opinion. The user decides.
3. Show what the author thinks is stated wrongly first, then what is not settled.
   Check the first against the source: some will be false and some only wording.
   The second are questions for the user or for the source. Do not answer them from the code.
4. A line "could not make the X to call the function with" is most likely the test's own
   mistake. Look whether the documentation promises the case. If not, it says nothing.
5. If nothing disagrees, say that these tests found nothing. Do not say the
   function is correct.

## Do not

- Do not write the tests yourself in place of the tool. You may have seen the code.
- Do not change the code, the tests or the docstring to make a disagreement go
  away unless the user has decided which one is wrong.
- Do not write a docstring from the code and then run the tool. The tests would
  only repeat the code. If there is no documentation, ask for the paper,
  standard or equation the function implements and pass it with `--source`.
