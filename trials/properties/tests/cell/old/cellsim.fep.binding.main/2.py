import pytest

from cellsim.fep.binding import main

SUBCOMMANDS = ["validate", "dg", "ddg", "bench"]
# Relative path that is never created by these tests.
MISSING = "cellsim_nonexistent_dir_for_test/missing_input"


def run(argv):
    """Return the exit status, whether main returns it or raises SystemExit."""
    try:
        return main(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1


def run_bad_input(argv):
    """Like run, but an uncaught exception also counts as failure (status 1)."""
    try:
        return run(argv)
    except Exception:
        return 1


def test_top_level_help_succeeds_and_lists_four_subcommands(capsys):
    status = run(["--help"])
    text = capsys.readouterr().out
    assert status == 0  # help request is a successful CLI run: status 0
    for name in SUBCOMMANDS:  # the 4 documented subcommands
        assert name in text


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help_succeeds(name, capsys):
    status = run([name, "--help"])
    text = capsys.readouterr().out
    assert status == 0  # help request: status 0
    assert name in text


def test_dg_help_documents_sample_flag(capsys):
    status = run(["dg", "--help"])
    assert status == 0  # help request: status 0
    assert "--sample" in capsys.readouterr().out  # documented dg option


def test_bench_help_documents_resume_flag(capsys):
    status = run(["bench", "--help"])
    assert status == 0  # help request: status 0
    assert "--resume" in capsys.readouterr().out  # documented bench option


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],  # needs 1 positional (yaml), given 0
        ["dg"],  # needs 2 positionals (SMILES, receptor), given 0
        ["dg", "CCO"],  # needs 2, given 1
        ["ddg"],  # needs 3 positionals (SMI_A, SMI_B, receptor), given 0
        ["ddg", "CCO"],  # needs 3, given 1
        ["ddg", "CCO", "CCN"],  # needs 3, given 2
        ["bench"],  # needs 1 positional (yaml), given 0
    ],
)
def test_missing_required_arguments_do_not_succeed(argv):
    assert run_bad_input(argv) != 0  # incomplete command: non-zero status


def test_unknown_subcommand_does_not_succeed():
    # "not-a-command" is not one of the 4 documented subcommands
    assert run_bad_input(["not-a-command"]) != 0


def test_validate_nonexistent_yaml_does_not_succeed():
    # nothing to validate, so the check cannot pass: non-zero status
    assert run_bad_input(["validate", MISSING + ".yaml"]) != 0


def test_bench_nonexistent_yaml_does_not_succeed():
    # no batch definition to run: non-zero status
    assert run_bad_input(["bench", MISSING + ".yaml"]) != 0


# NOT SETTLED: ddg is described as "A→B" by subtraction, without an explicit order or unit. Is it ΔG(B) − ΔG(A), and is it reported in kcal/mol or kJ/mol?
# NOT SETTLED: validate runs Lipinski, stereo and pKa checks. Should a readable compound that only triggers one of these findings return zero (warning) or non-zero (failure)?
