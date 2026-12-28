import os
import sys

import pytest

from virtualenv.app_data.cache_migration import cache_dir_with_migration

# The documentation gives no legacy location, new location or override mechanism,
# so these tests cover only a clean profile with no legacy app data.
# No numeric quantities are documented, so there is no arithmetic to show.

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the user profile cannot be safely redirected by environment variables alone",
)


@pytest.fixture(autouse=True)
def clean_profile(monkeypatch, tmp_path):
    """Redirect the user profile so that real app data is never migrated."""
    for name in list(os.environ):
        if name.startswith(("XDG_", "VIRTUALENV_")):
            monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(home / name.lower()))


def test_writable_call_with_nothing_to_migrate_returns_path():
    result = cache_dir_with_migration(read_only=False)
    # no legacy data -> no incomplete migration -> a path, not None
    assert isinstance(result, str)
    assert result != ""


def test_read_only_call_returns_path():
    result = cache_dir_with_migration(read_only=True)
    # None is documented only for an incomplete writable migration
    assert isinstance(result, str)
    assert result != ""


def test_repeated_writable_calls_return_same_directory():
    first = cache_dir_with_migration(read_only=False)
    second = cache_dir_with_migration(read_only=False)
    # same profile, nothing to migrate -> the same cache directory
    assert first is not None
    assert second == first


def test_repeated_read_only_calls_return_same_directory():
    first = cache_dir_with_migration(read_only=True)
    second = cache_dir_with_migration(read_only=True)
    # same profile, unchanged state -> the same cache directory
    assert first is not None
    assert second == first


def test_read_only_is_keyword_only():
    # the signature places read_only after "*"
    with pytest.raises(TypeError):
        cache_dir_with_migration(False)


def test_read_only_is_required():
    # the signature gives read_only no default
    with pytest.raises(TypeError):
        cache_dir_with_migration()


# NOT SETTLED: "whether the caller needs an existing directory" does not say what happens if none exists, so should a read-only call on a clean profile create it, return a nonexistent path, or return None?
# NOT SETTLED: the legacy and new locations and the meaning of "incomplete" are not given, so which path should each mode return when legacy data is present or only partly migrated?
