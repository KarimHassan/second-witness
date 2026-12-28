import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tox.config.cli.parser import Parsed
from tox.config.loader.api import ConfigLoadArgs
from tox.config.loader.replacer import ReplaceReference, replace_command_lines
from tox.config.main import Config
from tox.config.source.api import Source


def _expand(value, pos_args=None, single_command=False):
    root = Path.cwd()
    source = MagicMock(spec=Source)
    source.path = root / "tox.ini"
    conf = Config(source, Parsed(override=[]), root, pos_args, root / ".tox", [])
    reference = MagicMock(spec=ReplaceReference)
    args = ConfigLoadArgs(chain=[], name=None, env_name=None)
    return replace_command_lines(conf, reference, value, args, single_command=single_command)


@pytest.mark.parametrize("single_command", [False, True])
def test_text_without_tokens_is_unchanged(single_command):
    # no tokens, so the output is the input
    assert _expand("python -V", single_command=single_command) == "python -V"


def test_multiple_lines_without_tokens_are_kept():
    # two commands and no tokens, so both lines remain as written
    assert _expand("python -V\npip list") == "python -V\npip list"


def test_environment_variable_is_replaced(monkeypatch):
    monkeypatch.setenv("RCL_VALUE", "alpha")
    # "echo " + "alpha" = "echo alpha"
    assert _expand("echo {env:RCL_VALUE}") == "echo alpha"


def test_environment_default_used_when_unset(monkeypatch):
    monkeypatch.delenv("RCL_MISSING", raising=False)
    # variable is unset, so the default "beta" is used
    assert _expand("echo {env:RCL_MISSING:beta}") == "echo beta"


def test_tokens_on_every_line_are_replaced(monkeypatch):
    monkeypatch.setenv("RCL_ONE", "first")
    monkeypatch.setenv("RCL_TWO", "second")
    # line 1: "echo first"; line 2: "echo second"
    assert _expand("echo {env:RCL_ONE}\necho {env:RCL_TWO}") == "echo first\necho second"


def test_multiple_tokens_on_one_line_are_replaced(monkeypatch):
    monkeypatch.setenv("RCL_ONE", "first")
    monkeypatch.setenv("RCL_TWO", "second")
    # "cmd " + "first" + " " + "second"
    assert _expand("cmd {env:RCL_ONE} {env:RCL_TWO}") == "cmd first second"


def test_path_separator_token():
    # "a" + os.sep + "b"
    assert _expand("ls a{/}b") == "ls a" + os.sep + "b"


def test_path_list_separator_token():
    # "a" + os.pathsep + "b"
    assert _expand("echo a{:}b") == "echo a" + os.pathsep + "b"


def test_posargs_are_substituted():
    # posargs ("-x", "-v") joined with a space: "-x -v"
    assert _expand("pytest {posargs}", pos_args=["-x", "-v"]) == "pytest -x -v"


def test_posargs_default_used_without_positional_arguments():
    # nothing was passed after "--", so the default "tests" is used
    assert _expand("pytest {posargs:tests}") == "pytest tests"


def test_positional_arguments_override_default():
    # passed argument "unit" replaces the default "tests"
    assert _expand("pytest {posargs:tests}", pos_args=["unit"]) == "pytest unit"


def test_posargs_are_substituted_on_each_line():
    # each command receives "-q"
    assert _expand("a {posargs}\nb {posargs}", pos_args=["-q"]) == "a -q\nb -q"


def test_single_command_quoted_argument_spanning_lines(monkeypatch):
    monkeypatch.setenv("RCL_VALUE", "alpha")
    value = 'python -c "\nprint(\'{env:RCL_VALUE}\')\n"'
    # only the token changes to "alpha"; the quotes and newlines remain
    expected = 'python -c "\nprint(\'alpha\')\n"'
    assert _expand(value, single_command=True) == expected


# NOT SETTLED: positional arguments containing spaces or quotes can be inserted raw or shell-quoted; should each remain one argument in the resulting command, and with which quoting style?
# NOT SETTLED: escaped braces such as \{env:X\} are not active tokens, but should the returned command keep the backslashes or remove them?
