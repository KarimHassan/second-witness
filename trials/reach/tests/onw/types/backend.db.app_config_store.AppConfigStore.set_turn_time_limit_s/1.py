import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.db.app_config_store import AppConfigStore


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        from sqlmodel import SQLModel
    except ImportError:
        pass
    else:
        SQLModel.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def store(engine):
    return AppConfigStore(engine=engine)


def test_set_returns_stored_value(store):
    # 10 min * 60 s = 600 s
    assert store.set_turn_time_limit_s(600) == 600


def test_set_value_is_read_back(store):
    store.set_turn_time_limit_s(600)
    # 10 min * 60 s = 600 s
    assert store.get_turn_time_limit_s() == 600


def test_value_persists_for_new_store_on_same_engine(engine):
    AppConfigStore(engine=engine).set_turn_time_limit_s(1800)
    # 30 min * 60 s = 1800 s
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() == 1800


def test_later_value_replaces_earlier_value(store):
    store.set_turn_time_limit_s(600)
    # 20 min * 60 s = 1200 s
    assert store.set_turn_time_limit_s(1200) == 1200
    assert store.get_turn_time_limit_s() == 1200


def test_zero_is_returned_as_zero_not_none(store):
    result = store.set_turn_time_limit_s(0)
    # 0 means "no limit" and is a stored choice
    assert result is not None
    assert result == 0


def test_zero_is_persisted_distinct_from_unset(engine):
    AppConfigStore(engine=engine).set_turn_time_limit_s(0)
    result = AppConfigStore(engine=engine).get_turn_time_limit_s()
    # stored 0 ("no limit"), not None ("unset")
    assert result is not None
    assert result == 0


def test_zero_replaces_positive_limit(store):
    store.set_turn_time_limit_s(600)
    # 0 = no limit, replacing 600
    assert store.set_turn_time_limit_s(0) == 0
    assert store.get_turn_time_limit_s() == 0


def test_none_clears_stored_limit(engine):
    store = AppConfigStore(engine=engine)
    store.set_turn_time_limit_s(600)
    # cleared, so nothing is stored
    assert store.set_turn_time_limit_s(None) is None
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() is None


def test_none_clears_stored_zero(store):
    store.set_turn_time_limit_s(0)
    # cleared, so "no limit" is no longer stored
    assert store.set_turn_time_limit_s(None) is None
    assert store.get_turn_time_limit_s() is None


def test_value_can_be_set_again_after_clearing(store):
    store.set_turn_time_limit_s(600)
    store.set_turn_time_limit_s(None)
    # 15 min * 60 s = 900 s
    assert store.set_turn_time_limit_s(900) == 900
    assert store.get_turn_time_limit_s() == 900


def test_setting_and_clearing_limit_keeps_other_settings(store):
    store.set_budget(25.0)
    store.set_flag("example_flag", True)

    store.set_turn_time_limit_s(600)
    # budget stays 25 USD and the flag stays True
    assert store.get_budget() == pytest.approx(25.0)
    assert store.get_flag("example_flag") is True

    store.set_turn_time_limit_s(None)
    # clearing the limit affects only the limit
    assert store.get_budget() == pytest.approx(25.0)
    assert store.get_flag("example_flag") is True

# NOT SETTLED: allowed positive values are not stated; should a very short or very long limit (e.g. 1 s or 604800 s) be stored unchanged, clamped, or rejected?
