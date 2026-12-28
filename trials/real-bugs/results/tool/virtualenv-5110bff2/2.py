import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest

from virtualenv.config.cli.parser import VirtualEnvOptions
from virtualenv.seed.embed.via_app_data.via_app_data import FromAppData


def make_seeder(**overrides):
    values = {
        "no_seed": False,
        "download": False,
        "extra_search_dir": [],
        "pip": "bundle",
        "setuptools": "bundle",
        "wheel": "bundle",
        "no_pip": False,
        "no_setuptools": False,
        "no_wheel": True,
        "no_periodic_update": True,
        "symlink_app_data": False,
        "app_data": MagicMock(),
    }
    values.update(overrides)
    return FromAppData(VirtualEnvOptions(**values))


def make_creator():
    creator = MagicMock()
    creator.interpreter.version_release_str = f"{sys.version_info[0]}.{sys.version_info[1]}"
    creator.interpreter.version_info = sys.version_info
    creator.env = {}
    return creator


def make_installer_class():
    installer_class = MagicMock()
    installer_class.__name__ = "FakeInstall"
    return installer_class


def run_with_fake_installer(seeder):
    installer_class = make_installer_class()
    with patch.object(FromAppData, "installer_class", return_value=installer_class):
        result = seeder.run(make_creator())
    return result, installer_class


def test_run_installs_each_enabled_seed_package():
    result, installer_class = run_with_fake_installer(make_seeder())

    assert result is None
    # pip + setuptools = 2 images; wheel is disabled
    assert installer_class.call_count == 2
    used = [repr(call) for call in installer_class.call_args_list]
    assert sum("pip-" in text for text in used) == 1
    assert sum("setuptools-" in text for text in used) == 1


@pytest.mark.parametrize(
    ("disabled", "expected", "absent"),
    [
        ("no_setuptools", "pip-", "setuptools-"),
        ("no_pip", "setuptools-", "pip-"),
    ],
)
def test_run_skips_disabled_package(disabled, expected, absent):
    _, installer_class = run_with_fake_installer(make_seeder(**{disabled: True}))

    # 2 default packages - 1 disabled = 1 image
    assert installer_class.call_count == 1
    used = repr(installer_class.call_args)
    assert expected in used
    assert absent not in used


def test_run_installs_nothing_when_all_packages_disabled():
    _, installer_class = run_with_fake_installer(make_seeder(no_pip=True, no_setuptools=True))

    # 2 default packages - 2 disabled = 0 images
    assert installer_class.call_count == 0


def test_run_raises_runtime_error_when_image_cannot_be_built():
    installer_class = make_installer_class()
    installer_class.side_effect = OSError("cannot build image")

    with patch.object(FromAppData, "installer_class", return_value=installer_class):
        with pytest.raises(RuntimeError):
            make_seeder().run(make_creator())


def test_run_raises_runtime_error_when_download_fails():
    seeder = make_seeder(download=True, pip="0.0.1", no_setuptools=True)
    installer_class = make_installer_class()

    # Block every child process, so the download fails without touching the network.
    with patch.object(subprocess.Popen, "_execute_child", side_effect=OSError("download blocked")):
        with patch.object(FromAppData, "installer_class", return_value=installer_class):
            with pytest.raises(RuntimeError):
                seeder.run(make_creator())
