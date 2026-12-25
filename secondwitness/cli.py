"""The secondwitness command."""

import sys
from importlib.resources import files

USAGE = """\
usage: secondwitness COMMAND [options]

  witness       check one function against tests written without seeing it
  check         do that for the functions you have just changed
  settle        put away something check showed that is not a mistake
  scan          check many functions of a package, with one report
  audit         see which planted mistakes a test file catches (experimental)
  pilot         rescore the saved pilot; needs a clone of the repository
  instructions  print the instruction file for coding assistants

secondwitness COMMAND --help explains each one."""


def main():
    command, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if command == "witness":
        from .witness import main as run
    elif command == "check":
        from .check import main as run
    elif command == "settle":
        from .check import settle as run
    elif command == "scan":
        from .scan import main as run
    elif command == "audit":
        from .run import main as run
    elif command == "pilot":
        from .evaluate import main as run
    elif command == "instructions":
        print(files("secondwitness").joinpath("SKILL.md").read_text(encoding="utf-8"), end="")
        return 0
    else:
        asked = command in ("-h", "--help", "help")
        print(USAGE, file=sys.stdout if asked else sys.stderr)
        return 0 if asked else 2
    return run(rest)
