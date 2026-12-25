import pytest

from backend.services.actual_sync.compat import migration_number


@pytest.mark.parametrize(
    "file, expected",
    [
        # leading timestamp 1632571489012, read as a base-10 integer
        ("1632571489012_remove_cache.js", 1632571489012),
        # leading timestamp 1548957970627, read as a base-10 integer
        ("1548957970627_remove_db_version.sql", 1548957970627),
        # leading timestamp 1550601598648, read as a base-10 integer
        ("1550601598648_payees.sql", 1550601598648),
        # leading timestamp 1555786194328; later underscores belong to the name
        ("1555786194328_remove_category_group_unique.sql", 1555786194328),
    ],
)
def test_returns_leading_number_of_migration_file(file, expected):
    result = migration_number(file)
    assert result == expected
    assert isinstance(result, int)


def test_files_with_different_timestamps_get_different_numbers():
    first = migration_number("1550601598648_payees.sql")
    second = migration_number("1555786194328_payees.sql")
    # 1555786194328 - 1550601598648 = 5184595680
    assert second - first == 5184595680


@pytest.mark.parametrize(
    "file",
    [
        "remove_cache.js",
        "payees.sql",
        "not a migration",
        "_payees.sql",
        "payees_1550601598648.sql",
    ],
)
def test_refuses_name_without_leading_number(file):
    with pytest.raises(Exception):
        migration_number(file)


@pytest.mark.parametrize(
    "file",
    [
        "../1550601598648_payees.sql",
        "/etc/1550601598648_payees.sql",
        "1550601598648_../../secret.sql",
        "1550601598648_payees.sql/../../secret",
        "https://example.invalid/1550601598648_payees.sql",
    ],
)
def test_refuses_paths_and_urls_from_server(file):
    with pytest.raises(Exception):
        migration_number(file)


@pytest.mark.parametrize(
    "file",
    [
        "1550601598648_payees.exe",
        "1550601598648_payees.sql.exe",
        "1550601598648_payees.sql?raw=1",
        "1550601598648_payees.sql\n",
        " 1550601598648_payees.sql",
    ],
)
def test_refuses_wrong_extension_or_extra_characters(file):
    with pytest.raises(Exception):
        migration_number(file)


# NOT SETTLED: "the shape Actual uses" is not defined, so which extensions, name characters and digit counts are valid? These tests assume digits, underscore, name, then .sql or .js.
