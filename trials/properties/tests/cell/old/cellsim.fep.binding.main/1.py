import sys

import pytest

from cellsim.fep.binding import main

SUBCOMMANDS = ["validate", "dg", "ddg", "bench"]

# Paths that are never created; no test writes or reads a real input file.
MISSING_YAML = "cellsim_nonexistent_input_7f3a9c.yaml"


def _run(argv):
    """Return the exit status, whether main returns it or argparse exits."""
    try:
        return main(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code


def _assert_fails(argv):
    """Assert that the invocation does not report success."""
    try:
        status = _run(argv)
    except OSError:
        return
    assert status != 0


def test_top_level_help_succeeds_and_lists_all_four_subcommands(capsys):
    # Help is a successful CLI invocation: status 0
    assert _run(["--help"]) == 0
    out = capsys.readouterr().out
    # 4 documented subcommands: validate, dg, ddg, bench
    for name in SUBCOMMANDS:
        assert name in out


@pytest.mark.parametrize("subcommand", SUBCOMMANDS)
def test_each_documented_subcommand_has_help(subcommand, capsys):
    # A documented subcommand exists, so its help succeeds: status 0
    assert _run([subcommand, "--help"]) == 0
    assert subcommand in capsys.readouterr().out


def test_dg_help_documents_sample_flag(capsys):
    # dg is documented to accept --sample; help status 0
    assert _run(["dg", "--help"]) == 0
    assert "--sample" in capsys.readouterr().out


def test_bench_help_documents_resume_flag(capsys):
    # bench is documented to accept --resume; help status 0
    assert _run(["bench", "--help"]) == 0
    assert "--resume" in capsys.readouterr().out


def test_argv_none_reads_process_arguments(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cellsim fep-binding", "--help"])
    # argv=None means the process arguments (here --help): status 0
    assert _run(None) == 0
    out = capsys.readouterr().out
    for name in SUBCOMMANDS:
        assert name in out


def test_unknown_subcommand_does_not_succeed():
    # "not-a-command" is none of the 4 documented subcommands: status != 0
    _assert_fails(["not-a-command"])


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],             # needs <yaml>: 0 of 1 positionals
        ["dg"],                   # needs <SMILES> <receptor.pdb>: 0 of 2
        ["dg", "CCO"],            # 1 of 2
        ["ddg"],                  # needs <SMI_A> <SMI_B> <receptor.pdb>: 0 of 3
        ["ddg", "CCO"],           # 1 of 3
        ["ddg", "CCO", "CCN"],    # 2 of 3
        ["bench"],                # needs <yaml>: 0 of 1
    ],
)
def test_missing_required_arguments_do_not_succeed(argv):
    # Fewer positionals than documented: status != 0
    _assert_fails(argv)


def test_validate_missing_yaml_does_not_succeed():
    # A hygiene check cannot pass on input that does not exist: status != 0
    _assert_fails(["validate", MISSING_YAML])


def test_bench_missing_yaml_does_not_succeed():
    # A YAML-driven batch has nothing to run without its YAML: status != 0
    _assert_fails(["bench", MISSING_YAML])


# NOT SETTLED: ddg is described as ΔΔG(A→B) by subtraction without giving the order, so is it ΔG(B) − ΔG(A) or ΔG(A) − ΔG(B)?
# NOT SETTLED: no exit codes are given for validate findings, so should a Lipinski violation or undefined stereocentre return nonzero or only warn and return 0?
