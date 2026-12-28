import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tox.config.cli.parser import Parsed
from tox.config.loader.api import ConfigLoadArgs
from tox.config.loader.replacer import ReplaceReference, replace_command_lines
from tox.config.main import Config
from tox.session.env_select import CliEnv


def _run(value, pos_args=None, *, single_command=False):
    root = Path.cwd() / "project"
    source = MagicMock()
    source.path = root / "tox.ini"
    options = Parsed(override=[], env=CliEnv(), work_dir=None, root_dir=None, config_file=source.path)
    conf = Config(source, options, root, pos_args, root / ".tox", [])
    reference = MagicMock(spec=ReplaceReference)
    args = ConfigLoadArgs([], None, None)
    return replace_command_lines(conf, reference, value, args, single_command=single_command)


@pytest.mark.parametrize("single_command", [False, True])
def test_text_without_tokens_is_unchanged(single_command):
    # no tokens, so output == input
    assert _run("python -m pytest tests", single_command=single_command) == "python -m pytest tests"


def test_multiple_lines_without_tokens_are_preserved():
    # two commands with no tokens stay as two identical lines
    assert _run("echo one\necho two") == "echo one\necho two"


def test_directory_separator_token():
    # "a" + os.sep + "b"
    assert _run("echo a{/}b") == "echo a" + os.sep + "b"


def test_path_separator_token():
    # "a" + os.pathsep + "b"
    assert _run("echo a{:}b") == "echo a" + os.pathsep + "b"


def test_posargs_are_substituted():
    # ["alpha", "beta"] joined by one space = "alpha beta"
    assert _run("pytest {posargs}", ["alpha", "beta"]) == "pytest alpha beta"


def test_posargs_default_used_without_pos_args():
    # pos_args is None, so the default "tests" is used
    assert _run("pytest {posargs:tests}") == "pytest tests"


def test_posargs_override_default():
    # given "alpha" replaces the default "tests"
    assert _run("pytest {posargs:tests}", ["alpha"]) == "pytest alpha"


def test_token_on_every_line_is_replaced():
    # each of the 2 lines gets posargs "alpha"
    assert _run("echo {posargs}\nprintf {posargs}", ["alpha"]) == "echo alpha\nprintf alpha"


def test_environment_variable(monkeypatch):
    monkeypatch.setenv("REPLACER_TEST_VAR", "value")
    # variable is set to "value"
    assert _run("echo {env:REPLACER_TEST_VAR}") == "echo value"


def test_environment_variable_default(monkeypatch):
    monkeypatch.delenv("REPLACER_TEST_VAR", raising=False)
    # variable is unset, so the default "fallback" is used
    assert _run("echo {env:REPLACER_TEST_VAR:fallback}") == "echo fallback"


def test_nested_default(monkeypatch):
    monkeypatch.delenv("REPLACER_TEST_OUTER", raising=False)
    monkeypatch.delenv("REPLACER_TEST_INNER", raising=False)
    # outer unset -> inner token; inner unset -> "deep"
    assert _run("echo {env:REPLACER_TEST_OUTER:{env:REPLACER_TEST_INNER:deep}}") == "echo deep"


def test_apostrophe_on_one_line_does_not_stop_replacement_on_next(monkeypatch):
    monkeypatch.delenv("REPLACER_TEST_VAR", raising=False)
    result = _run("echo it's\necho {env:REPLACER_TEST_VAR:ok}")
    # line 2 is its own command, so its token resolves to "ok"
    assert result.split("\n")[1] == "echo ok"


def test_single_command_replaces_token_in_multiline_quoted_argument(monkeypatch):
    monkeypatch.delenv("REPLACER_TEST_VAR", raising=False)
    result = _run('python -c "\n{env:REPLACER_TEST_VAR:pass}\n"', single_command=True)
    # only the token changes, to its default "pass"
    assert result == 'python -c "\npass\n"'


def test_escaped_token_is_not_active():
    result = _run(r"echo \{posargs\}", ["alpha"])
    # escaped braces are not a token, so "alpha" is not inserted
    assert "alpha" not in result
    assert "posargs" in result


# NOT SETTLED: a positional argument containing spaces or shell characters could be quoted in several ways (POSIX or Windows rules, inside or outside existing quotes); which quoting should the result use?
# NOT SETTLED: an escaped token such as \{posargs\} is inactive, but should the returned string keep the backslashes or remove them?
