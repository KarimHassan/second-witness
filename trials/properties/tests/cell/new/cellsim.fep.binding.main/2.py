import pytest

from cellsim.fep.binding import main

SUBCOMMANDS = ["validate", "dg", "ddg", "bench"]


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    # Keeps any output the CLI writes out of the real working directory.
    monkeypatch.chdir(tmp_path)


def run(argv):
    """Return the exit status, whether main returns it or argparse raises SystemExit."""
    try:
        status = main(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    assert isinstance(status, int)  # signature: main(argv=None) -> int
    return status


def test_top_level_help_succeeds_and_lists_all_four_subcommands(capsys):
    status = run(["--help"])
    text = capsys.readouterr().out
    assert status == 0  # a help request is a successful run: status 0
    for name in SUBCOMMANDS:  # 4 documented: validate, dg, ddg, bench
        assert name in text


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_each_subcommand_help_succeeds(name, capsys):
    status = run([name, "--help"])
    assert status == 0  # documented subcommand + help request -> success
    assert name in capsys.readouterr().out


def test_dg_help_documents_sample_flag(capsys):
    assert run(["dg", "--help"]) == 0  # help -> 0
    assert "--sample" in capsys.readouterr().out  # documented dg option


def test_bench_help_documents_resume_flag(capsys):
    assert run(["bench", "--help"]) == 0  # help -> 0
    assert "--resume" in capsys.readouterr().out  # documented bench option


def test_unknown_subcommand_is_not_success():
    # "not-a-subcommand" is not among the 4 documented, so status != 0
    assert run(["not-a-subcommand"]) != 0


@pytest.mark.parametrize(
    "argv",
    [
        ["validate"],  # needs <yaml>: 0 of 1 given
        ["dg"],  # needs <SMILES> <receptor.pdb>: 0 of 2 given
        ["dg", "CCO"],  # 1 of 2 given
        ["ddg"],  # needs <SMI_A> <SMI_B> <receptor.pdb>: 0 of 3 given
        ["ddg", "CCO"],  # 1 of 3 given
        ["ddg", "CCO", "CCN"],  # 2 of 3 given
        ["bench"],  # needs <yaml>: 0 of 1 given
    ],
)
def test_missing_required_arguments_is_not_success(argv):
    # A required positional is absent, so the command cannot succeed.
    assert run(argv) != 0


@pytest.mark.parametrize("name", ["validate", "bench"])
def test_nonexistent_yaml_is_not_success(name, tmp_path):
    # There is no input to check or run, so reporting status 0 would be false.
    missing = tmp_path / "does_not_exist.yaml"
    try:
        status = run([name, str(missing)])
    except OSError:
        return  # an uncaught file error also ends the CLI unsuccessfully
    assert status != 0


# NOT SETTLED: the YAML schema for validate and bench is not given; what keys, units and compound entries make a valid file, so that successful runs can be tested?
# NOT SETTLED: ddg says ΔΔG(A→B) by subtraction but states no order; is it ΔG_bind(B) − ΔG_bind(A), and what should dg and ddg output in scaffold mode, where no MD is sampled?
