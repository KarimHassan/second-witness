import numpy as np
import pytest

from backend.services.actual_sync.compat import migration_number


@pytest.mark.parametrize(
    "file, expected",
    [
        # leading timestamp of the name = 1548957970627
        ("1548957970627_remove-db-version.sql", 1548957970627),
        # leading timestamp of the name = 1632571489012
        ("1632571489012_remove_cache.js", 1632571489012),
        # leading timestamp of the name = 1722804019000
        ("1722804019000_create_dashboard_table.sql", 1722804019000),
    ],
)
def test_returns_leading_number_of_actual_migration_name(file, expected):
    result = migration_number(file)
    assert isinstance(result, int)
    assert result == expected


def test_large_timestamp_is_exact():
    # leading timestamp = 1700000000000 + 1 = 1700000000001
    assert migration_number("1700000000001_add_column.sql") == 1700000000001


def test_distinct_files_keep_their_order():
    files = [
        "1548957970627_remove-db-version.sql",
        "1632571489012_remove_cache.js",
        "1722804019000_create_dashboard_table.sql",
    ]
    # timestamps in order: 1548957970627 < 1632571489012 < 1722804019000
    numbers = np.array([migration_number(f) for f in files], dtype=np.int64)
    assert np.all(np.diff(numbers) > 0)


@pytest.mark.parametrize(
    "file",
    [
        "remove_cache.sql",
        "abc_1632571489012.sql",
        "README.md",
        "1632571489012_remove_cache.exe",
        "../1632571489012_remove_cache.sql",
        "../../etc/passwd",
        "1632571489012_../../secret.sql",
        "https://example.com/1632571489012_remove_cache.sql",
        "1632571489012_remove_cache.sql?token=1",
    ],
)
def test_refuses_names_not_shaped_like_actual_migrations(file):
    with pytest.raises(Exception):
        migration_number(file)


# NOT SETTLED: "the shape Actual uses" is not defined, so which digit counts, name characters and extensions are accepted?
