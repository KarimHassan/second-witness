"""secondwitness witness, with the present request (old) or the changed one (new): ask.py old|new ARGUMENTS"""
import pathlib
import sys

from secondwitness import prompts, witness

if sys.argv[1] == "new":
    prompts.GAPS = (pathlib.Path(__file__).resolve().parent / "request.txt").read_text() + prompts.GAPS
sys.exit(witness.main(sys.argv[2:]))
