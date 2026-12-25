import pytest

from backend.services.actual_sync.compat import migration_number


@pytest.mark.parametrize(
    "name, expected",
    [
        # leading timestamp of the name: 1548957970627
        ("1548957970627_remove-db-version.sql", 1548957970627),
        # leading timestamp of the name: 1550601598648
        ("1550601598648_payees.sql", 1550601598648),
        # leading timestamp of the name: 1632571489012
        ("1632571489012_remove_cache.js", 1632571489012),
    ],
)
def test_returns_leading_number_of_actual_migration_name(name, expected):
    assert migration_number(name) == expected


def test_result_is_int():
    assert type(migration_number("1550601598648_payees.sql")) is int


def test_numbers_preserve_migration_order():
    # 1548957970627 < 1550601598648 < 1632571489012
    names = [
        "1632571489012_remove_cache.js",
        "1548957970627_remove-db-version.sql",
        "1550601598648_payees.sql",
    ]
    # expected order of the input indexes by timestamp: names[1], names[2], names[0]
    assert sorted(names, key=migration_number) == [names[1], names[2], names[0]]


@pytest.mark.parametrize(
    "name",
    [
        "",
        "payees.sql",
        "_payees.sql",
        "abc_payees.sql",
        "1550601598648",
        "1550601598648_payees",
        "1550601598648_payees.exe",
        "-1550601598648_payees.sql",
        " 1550601598648_payees.sql",
        "1550601598648_payees.sql ",
        "1550601598648_payees.sql\n",
        "1550601598648_payees.sql.bak",
    ],
)
def test_refuses_names_not_shaped_like_a_migration(name):
    with pytest.raises(Exception):
        migration_number(name)


@pytest.mark.parametrize(
    "name",
    [
        "../1550601598648_payees.sql",
        "migrations/1550601598648_payees.sql",
        "1550601598648_../../secret.sql",
        "1550601598648_a/b.sql",
        "1550601598648_a\\b.sql",
        "1550601598648_payees.sql?x=1",
        "1550601598648_payees.sql#frag",
        "http://example.invalid/1550601598648_payees.sql",
    ],
)
def test_refuses_paths_and_url_tricks(name):
    with pytest.raises(Exception):
        migration_number(name)


# NOT SETTLED: the accepted shape is not spelled out (digit count of the prefix, characters allowed after the underscore such as capitals, dots or spaces), so which names exactly should be accepted?
