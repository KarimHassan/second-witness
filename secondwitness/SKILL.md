---
name: second-witness
description: Check a documented numerical Python function against tests written by an assistant that never saw the code. Use when asked whether a scientific function is correct, or before counting AI-written tests of it as evidence.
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
- The run calls a model on the user's account and then executes the tests it
  wrote. Tell the user both before the first run.
- Tests are saved in `witness_tests.py`, or where `--keep` says, replacing any
  earlier file. Run them again without a model with `--tests FILE` in place of
  `--model`.

Exit status 0 means no disagreement. 1 means at least one, or that the run
failed: read the message.

## Report the result

1. Show every disagreement: what the code returned, what the test expected, and
   the arithmetic in the comment beside that value in the saved file.
2. Say which of the three could be wrong: the code, the test, or the
   documentation. Give your reading as an opinion. The user decides.
3. If nothing disagrees, say that these tests found nothing. Do not say the
   function is correct.

## Do not

- Do not write the tests yourself in place of the tool. You may have seen the code.
- Do not change the code, the tests or the docstring to make a disagreement go
  away unless the user has decided which one is wrong.
- Do not write a docstring from the code and then run the tool. The tests would
  only repeat the code. If there is no documentation, ask for the paper,
  standard or equation the function implements.
