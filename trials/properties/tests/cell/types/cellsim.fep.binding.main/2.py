import re
import sys

import pytest

from cellsim.fep.binding import main

# Nonexistent input path. Nothing is created or read.
MISSING_YAML = "cellsim_nonexistent_input_7f3a9c1e.yaml"

SUBCOMMANDS = ["validate", "dg", "ddg", "bench"]


def _exit_code(argv):
    """Return the CLI status, whether main returns it or argparse exits."""
    try:
        return main(argv)
    except SystemExit as exc:
        return exc.code


def _help_text(argv, capsys):
    code = _exit_code(argv)
    captured = capsys.readouterr()
    assert code in (0, None)  # asking for help is a successful invocation
    return captured.out + captured.err


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_top_level_help_lists_each_documented_subcommand(name, capsys):
    text = _help_text(["--help"], capsys)
    # Word boundaries stop "ddg" from satisfying the check for "dg".
    assert re.search(rf"\b{name}\b", text)


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_each_subcommand_has_help(name, capsys):
    text = _help_text([name, "--help"], capsys)
    assert re.search(rf"\b{name}\b", text)


def test_dg_help_offers_sample_flag(capsys):
    assert "--sample" in _help_text(["dg", "--help"], capsys)


def test_bench_help_offers_resume_flag(capsys):
    assert "--resume" in _help_text(["bench", "--help"], capsys)


def test_argv_none_reads_process_arguments(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cellsim-fep-binding", "--help"])
    text = _help_text(None, capsys)
    for name in SUBCOMMANDS:  # all four documented subcommands
        assert re.search(rf"\b{name}\b", text)


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],            # needs <yaml>: 0 of 1 given
        ["dg"],                  # needs <SMILES> <receptor.pdb>: 0 of 2 given
        ["dg", "CCO"],           # 1 of 2 given
        ["ddg"],                 # needs <SMI_A> <SMI_B> <receptor.pdb>: 0 of 3 given
        ["ddg", "CCO", "CCN"],   # 2 of 3 given
        ["bench"],               # needs <yaml>: 0 of 1 given
    ],
)
def test_missing_required_arguments_do_not_report_success(argv):
    code = _exit_code(argv)
    assert code not in (0, None)


def test_unknown_subcommand_does_not_report_success():
    code = _exit_code(["not-a-subcommand"])
    assert code not in (0, None)


@pytest.mark.parametrize("name", ["validate", "bench"])
def test_nonexistent_yaml_does_not_report_success(name):
    try:
        code = _exit_code([name, MISSING_YAML])
    except (OSError, ValueError):
        return  # raising is also a failure report
    assert code not in (0, None)


# NOT SETTLED: the exit status of `validate` for a readable input with advisory findings (Lipinski violation, unassigned stereo, pKa concern) is not given; which findings should return nonzero, and with what code?
# NOT SETTLED: the sign and unit of ΔΔG(A→B) are not stated; is it ΔG(B) − ΔG(A) or the reverse, and is it reported in kcal/mol or kJ/mol?
