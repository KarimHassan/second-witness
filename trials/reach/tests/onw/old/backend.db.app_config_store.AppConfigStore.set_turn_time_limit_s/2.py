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
    yield eng
    eng.dispose()


@pytest.fixture
def store(engine):
    return AppConfigStore(engine=engine)


@pytest.mark.parametrize(
    "seconds",
    [
        600,   # 10 min * 60 s = 600
        900,   # 15 min * 60 s = 900
        3600,  # 60 min * 60 s = 3600
    ],
)
def test_set_returns_and_persists_value(store, seconds):
    assert store.set_turn_time_limit_s(seconds) == seconds
    assert store.get_turn_time_limit_s() == seconds


def test_zero_is_stored_as_no_limit_not_as_unset(store):
    result = store.set_turn_time_limit_s(0)
    assert result == 0  # 0 = no limit
    assert result is not None
    stored = store.get_turn_time_limit_s()
    assert stored == 0  # 0 is a stored choice, distinct from None (unset)
    assert stored is not None


def test_none_clears_a_stored_limit(store):
    store.set_turn_time_limit_s(600)  # 10 min * 60 s = 600
    assert store.set_turn_time_limit_s(None) is None
    assert store.get_turn_time_limit_s() is None


def test_none_clears_a_stored_no_limit(store):
    store.set_turn_time_limit_s(0)
    assert store.set_turn_time_limit_s(None) is None
    assert store.get_turn_time_limit_s() is None


def test_later_value_replaces_earlier_value(store):
    store.set_turn_time_limit_s(600)  # 10 * 60 = 600
    assert store.set_turn_time_limit_s(1200) == 1200  # 20 * 60 = 1200
    assert store.get_turn_time_limit_s() == 1200


def test_value_can_be_set_again_after_clearing(store):
    store.set_turn_time_limit_s(600)  # 10 * 60 = 600
    store.set_turn_time_limit_s(None)
    assert store.set_turn_time_limit_s(900) == 900  # 15 * 60 = 900
    assert store.get_turn_time_limit_s() == 900


def test_value_is_visible_to_a_new_store_on_the_same_engine(engine, store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() == 1800


def test_setting_and_clearing_limit_leaves_budget_alone(store):
    store.set_budget(25.0)
    store.set_turn_time_limit_s(600)  # 10 * 60 = 600
    assert store.get_budget() == pytest.approx(25.0)
    store.set_turn_time_limit_s(None)
    assert store.get_budget() == pytest.approx(25.0)


# NOT SETTLED: bounds on positive limits are not stated, so should a very small or very large value (e.g. 1 or 604800 seconds) be stored unchanged, clamped, or rejected?
