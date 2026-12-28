import subprocess
import sys
import zipfile

import pytest

from virtualenv.run import session_via_cli
from virtualenv.seed.embed.via_app_data.via_app_data import FromAppData


def make_session(tmp_path, *extra, name="env"):
    args = [
        str(tmp_path / name),
        "--app-data",
        str(tmp_path / "app-data"),
        "--seeder",
        "app-data",
        "--no-periodic-update",
        "--no-setuptools",
        "--activators",
        "",
        *extra,
    ]
    session = session_via_cli(args, setup_logging=False, env={})
    assert isinstance(session.seeder, FromAppData)
    return session


def seed(tmp_path, *extra, name="env"):
    session = make_session(tmp_path, *extra, name=name)
    session.creator.run()
    session.seeder.run(session.creator)
    return tmp_path / name


def pip_dist_infos(dest):
    return list(dest.rglob("pip-*.dist-info"))


def env_python(dest):
    if sys.platform == "win32":
        return dest / "Scripts" / "python.exe"
    return dest / "bin" / "python"


def test_run_installs_pip_into_environment(tmp_path):
    dest = seed(tmp_path)

    # one requested seed package (pip; setuptools disabled) -> 1 pip distribution
    found = pip_dist_infos(dest)
    assert len(found) == 1
    assert (found[0] / "METADATA").is_file()
    assert (found[0].parent / "pip" / "__init__.py").is_file()


def test_run_makes_pip_importable_from_environment(tmp_path):
    dest = seed(tmp_path)

    result = subprocess.run(
        [str(env_python(dest)), "-I", "-c", "import pip; print(pip.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    )

    # the importable version equals the version in the dist-info folder name "pip-<version>.dist-info"
    expected = pip_dist_infos(dest)[0].name[len("pip-") : -len(".dist-info")]
    assert result.stdout.strip() == expected


def test_run_with_no_pip_installs_no_pip(tmp_path):
    dest = seed(tmp_path, "--no-pip")

    # 0 requested seed packages -> 0 pip distributions
    assert len(pip_dist_infos(dest)) == 0


def test_run_copies_packages_by_default(tmp_path):
    dest = seed(tmp_path)

    package = pip_dist_infos(dest)[0].parent / "pip"
    assert package.is_dir()
    assert not package.is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="symlink support is not guaranteed")
def test_run_symlinks_packages_when_requested(tmp_path):
    dest = seed(tmp_path, "--symlink-app-data")

    package = pip_dist_infos(dest)[0].parent / "pip"
    assert package.is_symlink()
    # the link target is the cached image inside the application data folder
    assert (tmp_path / "app-data").resolve() in package.resolve().parents


def test_run_seeds_a_second_environment_from_the_same_cache(tmp_path):
    first = seed(tmp_path, name="first")
    second = seed(tmp_path, name="second")

    # same app data and same request -> the same single distribution in each
    assert [p.name for p in pip_dist_infos(first)] == [p.name for p in pip_dist_infos(second)]
    assert len(pip_dist_infos(second)) == 1


def test_run_raises_runtime_error_when_image_cannot_be_built(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "pip-0.0.1-py3-none-any.whl").write_bytes(b"this is not a zip archive")
    session = make_session(tmp_path, "--extra-search-dir", str(wheels), "--pip", "0.0.1")
    session.creator.run()

    with pytest.raises(RuntimeError):
        session.seeder.run(session.creator)


def test_run_raises_runtime_error_for_wheel_entry_escaping_the_image(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    with zipfile.ZipFile(wheels / "pip-0.0.1-py3-none-any.whl", "w") as archive:
        archive.writestr("pip/__init__.py", "")
        archive.writestr("pip-0.0.1.dist-info/METADATA", "Metadata-Version: 2.1\nName: pip\nVersion: 0.0.1\n")
        archive.writestr("pip-0.0.1.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr("pip-0.0.1.dist-info/RECORD", "")
        archive.writestr("../escaped-entry.txt", "outside")
    session = make_session(tmp_path, "--extra-search-dir", str(wheels), "--pip", "0.0.1")
    session.creator.run()

    with pytest.raises(RuntimeError):
        session.seeder.run(session.creator)

    # an invalid entry must not be written anywhere -> 0 files of that name
    assert len(list(tmp_path.rglob("escaped-entry.txt"))) == 0


# NOT SETTLED: the documentation does not say what happens when the environment already holds a different version of a seed package; should run replace it or keep it?
