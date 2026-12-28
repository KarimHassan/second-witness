from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tox.config.cli.parse import Options
from tox.config.cli.parser import Parsed
from tox.config.source.api import Source
from tox.session.cmd.man import setup_man
from tox.session.env_select import CliEnv
from tox.session.state import State

SHELLS = ["/bin/bash", "/bin/zsh", "/usr/bin/fish"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("USERPROFILE", str(path))
    return path


def _make_state(root: Path) -> State:
    source = MagicMock(spec=Source)
    source.path = root / "tox.ini"
    parsed = Parsed(
        verbose=2,
        quiet=0,
        colored="no",
        work_dir=None,
        root_dir=root,
        config_file=None,
        override=[],
        command="man",
        env=CliEnv(),
        labels=[],
        factors=[],
        skip_env="",
    )
    options = Options(
        parsed=parsed,
        pos_args=None,
        source=source,
        cmd_handlers={"man": setup_man},
        log_handler=MagicMock(),
    )
    return State(options, ["man"])


def _run(root, capsys, caplog):
    state = _make_state(root)
    caplog.set_level(1)
    caplog.clear()
    capsys.readouterr()
    code = setup_man(state)
    captured = capsys.readouterr()
    text = "\n".join([captured.out, captured.err, *(record.getMessage() for record in caplog.records)])
    return code, text


@pytest.mark.parametrize("shell", SHELLS)
def test_returns_exit_code(shell, home, tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("SHELL", shell)

    code, _ = _run(tmp_path, capsys, caplog)

    assert isinstance(code, int)
    assert 0 <= code <= 255  # a process exit status is one byte: 0 .. 2**8 - 1 = 255


@pytest.mark.parametrize("shell", SHELLS)
def test_shows_information_about_man_page(shell, home, tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("SHELL", shell)

    _, text = _run(tmp_path, capsys, caplog)

    assert "man" in text.lower()  # the function reports on the tox man page


@pytest.mark.parametrize("shell", SHELLS)
def test_only_shows_instructions_without_installing(shell, home, tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("SHELL", shell)

    _run(tmp_path, capsys, caplog)

    assert list(home.iterdir()) == []  # 0 entries before + 0 installed by a "show" command = 0


@pytest.mark.parametrize("shell", SHELLS)
def test_repeated_calls_give_same_exit_code(shell, home, tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("SHELL", shell)

    first, _ = _run(tmp_path, capsys, caplog)
    second, _ = _run(tmp_path, capsys, caplog)

    assert second == first  # same inputs and nothing installed in between, so the same status


# NOT SETTLED: the documentation gives no exit code values; which code should be returned when the man page is found, and which when it is missing?
# NOT SETTLED: "current shell" is not defined; is it taken from $SHELL or the parent process, and what should be shown for an unrecognised shell or on Windows?
