# The docstring fixes no message text, exit status value or shell syntax, so these tests
# check only the general contract. Passing them is limited evidence of correctness.
import io
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tox.config.cli.parse import Options
from tox.config.cli.parser import Parsed
from tox.config.source.api import Source
from tox.report import ToxHandler
from tox.session.cmd.man import setup_man
from tox.session.env_select import CliEnv
from tox.session.state import State

SHELLS = ["/bin/bash", "/bin/zsh", "/usr/bin/fish"]


def _run(caplog, capsys):
    out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    err = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    parsed = Parsed(
        verbose=2,
        quiet=0,
        colored="no",
        stderr_color="RED",
        config_file=None,
        work_dir=None,
        root_dir=None,
        override=[],
        command="man",
        env=CliEnv(),
        labels=[],
        factors=[],
        skip_env="",
        no_capture=False,
        hash_seed=None,
    )
    # Source is abstract and no concrete subclass is documented, so use a stand-in.
    source = MagicMock(spec=Source)
    source.path = Path.cwd() / "tox.ini"
    handler = ToxHandler(level=logging.INFO, is_colored=False, out_err=(out, err))
    options = Options(
        parsed=parsed,
        pos_args=[],
        source=source,
        cmd_handlers={},
        log_handler=handler,
    )
    state = State(options, ["man"])

    caplog.set_level(logging.DEBUG)
    caplog.clear()
    capsys.readouterr()
    code = setup_man(state)

    printed = capsys.readouterr()
    out.flush()
    err.flush()
    text = "".join([
        printed.out,
        printed.err,
        caplog.text,
        out.buffer.getvalue().decode("utf-8"),
        err.buffer.getvalue().decode("utf-8"),
    ])
    return code, text


@pytest.mark.parametrize("shell", SHELLS)
def test_returns_integer_exit_code(shell, monkeypatch, caplog, capsys):
    monkeypatch.setenv("SHELL", shell)
    code, _ = _run(caplog, capsys)
    assert isinstance(code, int)  # documented return type: int
    assert 0 <= code <= 255  # process exit status is one byte: 0 to 2**8 - 1 = 255


@pytest.mark.parametrize("shell", SHELLS)
def test_shows_information_about_man_page(shell, monkeypatch, caplog, capsys):
    monkeypatch.setenv("SHELL", shell)
    _, text = _run(caplog, capsys)
    assert "man" in text.lower()  # the documented subject of the output is the man page


@pytest.mark.parametrize("shell", SHELLS)
def test_exit_code_is_repeatable(shell, monkeypatch, caplog, capsys):
    monkeypatch.setenv("SHELL", shell)
    first, _ = _run(caplog, capsys)
    second, _ = _run(caplog, capsys)
    assert first == second  # same state and shell, and showing information changes neither


# NOT SETTLED: the exit code is not defined, so which value means success, and what should be returned if the man page cannot be found?
# NOT SETTLED: "current shell" is not defined, so is it taken from $SHELL or the parent process, and what should each shell's instructions say?
