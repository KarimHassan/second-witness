import pytest

from backend.services.actual_sync.compat import migration_number


def test_sql_migration_is_recorded_under_its_leading_number():
    # "1548957970627_remove-db-version.sql": leading digits are 1548957970627
    assert migration_number("1548957970627_remove-db-version.sql") == 1548957970627


def test_js_migration_is_recorded_under_its_leading_number():
    # "1632571489012_remove_cache.js": leading digits are 1632571489012
    assert migration_number("1632571489012_remove_cache.js") == 1632571489012


def test_result_is_an_int():
    # leading digits are 1722717601000, returned as a number rather than text
    result = migration_number("1722717601000_reports_move_selected_categories.js")
    assert type(result) is int
    assert result == 1722717601000


def test_digits_later_in_the_name_are_not_part_of_the_number():
    # only the prefix before the first "_" counts: 1700000000000, not the trailing 2
    assert migration_number("1700000000000_add_column_2.sql") == 1700000000000


@pytest.mark.parametrize(
    "file",
    [
        "remove_cache.sql",
        "_remove_cache.sql",
        "abc_1632571489012.sql",
        "1632571489012",
        "1632571489012_remove_cache",
        "1632571489012_remove_cache.exe",
        "1632571489012_remove_cache.sql.exe",
        "../1632571489012_remove_cache.sql",
        "1632571489012_../../secret.sql",
        "migrations/1632571489012_remove_cache.sql",
        "1632571489012_remove_cache.sql?token=1",
        "https://example.invalid/1632571489012_remove_cache.sql",
    ],
)
def test_names_not_shaped_like_actual_migrations_are_refused(file):
    with pytest.raises(Exception):
        migration_number(file)


# NOT SETTLED: the documentation does not define "the shape Actual uses" or the recorded number; is it the digits before the first "_" in a "<digits>_<name>.sql|js" file, as these tests assume?
