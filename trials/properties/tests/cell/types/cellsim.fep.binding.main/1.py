import sys

import pytest

from cellsim.fep.binding import main

SUBCOMMANDS = ("validate", "dg", "ddg", "bench")

# Paths inside a directory that does not exist, so no input can be read.
NO_YAML = "/nonexistent_cellsim_test_dir/missing.yaml"
NO_PDB = "/nonexistent_cellsim_test_dir/missing.pdb"


def _run(argv):
    """Call main and return its exit status, whether returned or via SystemExit."""
    try:
        return main(argv)
    except SystemExit as exc:
        return exc.code


def _assert_not_success(argv):
    """A request that cannot be carried out must not report success (status 0).

    Any deliberate rejection is accepted. Errors that indicate a programming
    bug are re-raised, so that a crash does not count as a rejection.
    """
    try:
        status = main(argv)
    except SystemExit as exc:
        assert exc.code not in (0, None)
        return
    except (TypeError, AttributeError, NameError, ImportError):
        raise
    except Exception:
        return
    assert isinstance(status, int)
    # success is status 0, so a failed request must be non-zero
    assert status != 0


def test_help_lists_all_four_subcommands(capsys):
    status = _run(["--help"])
    captured = capsys.readouterr()
    text = captured.out + captured.err
    # a help request is a successful run: status 0
    assert status == 0
    # documented: validate, dg, ddg, bench = 4 subcommands
    for name in SUBCOMMANDS:
        assert name in text


def test_argv_none_reads_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cellsim fep-binding", "--help"])
    status = _run(None)
    captured = capsys.readouterr()
    text = captured.out + captured.err
    # same as passing ["--help"] explicitly: status 0, 4 subcommands listed
    assert status == 0
    for name in SUBCOMMANDS:
        assert name in text


def test_unknown_subcommand_is_not_success():
    _assert_not_success(["not-a-subcommand"])


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],                # needs <yaml>: 0 of 1 given
        ["dg"],                      # needs <SMILES> <pdb>: 0 of 2 given
        ["dg", "CCO"],               # 1 of 2 given
        ["ddg"],                     # needs <SMI_A> <SMI_B> <pdb>: 0 of 3 given
        ["ddg", "CCO", "CCN"],       # 2 of 3 given
        ["bench"],                   # needs <yaml>: 0 of 1 given
    ],
)
def test_missing_required_arguments_is_not_success(argv):
    _assert_not_success(argv)


def test_validate_missing_yaml_is_not_success():
    _assert_not_success(["validate", NO_YAML])


def test_bench_missing_yaml_is_not_success():
    _assert_not_success(["bench", NO_YAML])


def test_dg_missing_receptor_is_not_success():
    _assert_not_success(["dg", "CCO", NO_PDB])


def test_ddg_missing_receptor_is_not_success():
    _assert_not_success(["ddg", "CCO", "CCN", NO_PDB])


def test_dg_invalid_smiles_is_not_success():
    # "C1CC" opens ring bond 1 and never closes it: not a valid SMILES
    _assert_not_success(["dg", "C1CC", NO_PDB])


# NOT SETTLED: The sign of ΔΔG(A→B) is not defined by "two runs + subtraction". Is it ΔG_bind(B) − ΔG_bind(A), or the reverse?
# NOT SETTLED: The meaning of the returned int is not documented. Which status codes mean success, validation warnings, validation failure and Ctrl-C interruption?
