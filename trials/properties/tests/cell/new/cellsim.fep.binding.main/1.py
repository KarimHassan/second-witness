import pytest

from cellsim.fep.binding import main

SUBCOMMANDS = ["validate", "dg", "ddg", "bench"]


def _run(argv):
    """Exit status, whether main returns it or exits through SystemExit."""
    try:
        result = main(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    assert isinstance(result, int)  # signature: -> int
    return result


def test_top_level_help_succeeds_and_lists_all_four_subcommands(capsys):
    # Asking for help is a successful invocation: status 0.
    assert _run(["--help"]) == 0
    text = capsys.readouterr().out
    # The documentation names four subcommands: validate, dg, ddg, bench.
    for name in SUBCOMMANDS:
        assert name in text


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_each_documented_subcommand_has_help(name, capsys):
    # 4 documented subcommands, each help request succeeds: status 0.
    assert _run([name, "--help"]) == 0
    assert name in capsys.readouterr().out


@pytest.mark.parametrize(
    "name, option",
    [
        ("dg", "--sample"),    # documented: "--sample drives MD"
        ("bench", "--resume"), # documented: "--resume for restarting"
    ],
)
def test_documented_option_appears_in_subcommand_help(name, option, capsys):
    assert _run([name, "--help"]) == 0  # help succeeds: status 0
    assert option in capsys.readouterr().out


def test_unknown_subcommand_is_rejected():
    # Not one of the 4 documented subcommands, so status is not success (0).
    assert _run(["not-a-subcommand"]) != 0


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],                # needs <yaml>: 0 of 1 given
        ["dg"],                      # needs SMILES and pdb: 0 of 2 given
        ["dg", "CCO"],               # 1 of 2 given
        ["ddg"],                     # needs SMI_A, SMI_B, pdb: 0 of 3 given
        ["ddg", "CCO"],              # 1 of 3 given
        ["ddg", "CCO", "CCN"],       # 2 of 3 given
        ["bench"],                   # needs <yaml>: 0 of 1 given
    ],
)
def test_missing_required_arguments_do_not_report_success(argv):
    # Required positional arguments are absent: status != 0.
    assert _run(argv) != 0


@pytest.mark.parametrize("name", ["validate", "bench"])
def test_nonexistent_yaml_does_not_report_success(name):
    # There is no input to validate or benchmark, so status != 0.
    # Raising an OSError is also an acceptable way to fail.
    try:
        status = _run([name, "/nonexistent_cellsim_dir/missing.yaml"])
    except OSError:
        return
    assert status != 0


# NOT SETTLED: exit status of `validate` when the YAML parses but a compound only fails a hygiene rule such as Lipinski; should that return 0 with a warning or a nonzero status?
# NOT SETTLED: the unit of the reported ΔG_bind and ΔΔG is not stated; are they in kcal/mol or kJ/mol?
