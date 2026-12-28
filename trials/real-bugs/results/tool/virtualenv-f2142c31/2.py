import sys

import pytest

from virtualenv.app_data.cache_migration import cache_dir_with_migration


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    # The function may migrate app data, so keep it away from the real user's directories.
    # These tests use only pytest's temporary directory.
    if sys.platform == "win32":
        pytest.skip("environment variables may not redirect the user directories on Windows")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("VIRTUALENV_OVERRIDE_APP_DATA", raising=False)


def test_read_only_is_keyword_only():
    # Signature has "*" before read_only, so 1 positional argument is 1 too many.
    with pytest.raises(TypeError):
        cache_dir_with_migration(False)


def test_read_only_is_required():
    # Signature gives no default, so 0 arguments is 1 too few.
    with pytest.raises(TypeError):
        cache_dir_with_migration()


def test_read_only_call_returns_a_path():
    # None is documented only for an incomplete writable migration; read-only is not writable.
    result = cache_dir_with_migration(read_only=True)
    assert isinstance(result, str)  # str | None, minus the writable-only None = str
    assert result  # a path has at least 1 character


def test_writable_call_without_legacy_data_returns_a_path():
    # Empty home: 0 legacy items to migrate, so 0 migrations can remain incomplete.
    result = cache_dir_with_migration(read_only=False)
    assert isinstance(result, str)  # str | None, with no incomplete migration = str
    assert result  # a path has at least 1 character


def test_repeated_writable_calls_return_the_same_directory():
    # With nothing to migrate, both calls name the one cache directory.
    first = cache_dir_with_migration(read_only=False)
    second = cache_dir_with_migration(read_only=False)
    assert second == first  # 1 cache directory, so 1 distinct path


# NOT SETTLED: the cache and legacy locations are not stated, so migration and incomplete migration are not tested here; which paths and overrides define them, and what makes a migration incomplete?
# NOT SETTLED: "needs an existing directory" does not say what happens when none exists; should read_only=True then return a not-yet-created path, a legacy path, or create the directory?
