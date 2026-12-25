import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.db.app_config_store import AppConfigStore


@pytest.fixture
def engine():
    # One shared in-memory SQLite connection, so no files are written.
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
        1800,  # 30 min * 60 s = 1800 s
        3600,  # 1 h * 3600 s = 3600 s
        7200,  # 2 h * 3600 s = 7200 s
    ],
)
def test_set_returns_and_persists_value(store, seconds):
    assert store.set_turn_time_limit_s(seconds) == seconds  # stored value = input
    assert store.get_turn_time_limit_s() == seconds  # read back = input


def test_zero_is_stored_as_no_limit_not_unset(store):
    result = store.set_turn_time_limit_s(0)
    assert result is not None
    assert result == 0  # 0 = no limit
    stored = store.get_turn_time_limit_s()
    assert stored is not None
    assert stored == 0  # distinct from unset (None)


def test_none_clears_a_stored_value(store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    assert store.set_turn_time_limit_s(None) is None  # nothing stored after clearing
    assert store.get_turn_time_limit_s() is None  # unset reads as None


def test_none_clears_a_stored_zero(store):
    store.set_turn_time_limit_s(0)
    assert store.set_turn_time_limit_s(None) is None  # cleared, not "no limit"
    assert store.get_turn_time_limit_s() is None  # unset reads as None


def test_none_when_already_unset(store):
    assert store.set_turn_time_limit_s(None) is None  # nothing stored
    assert store.get_turn_time_limit_s() is None  # still unset


def test_later_value_replaces_earlier_one(store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    assert store.set_turn_time_limit_s(3600) == 3600  # 60 * 60 = 3600
    assert store.get_turn_time_limit_s() == 3600  # latest write wins


def test_can_set_again_after_clearing(store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    store.set_turn_time_limit_s(None)
    assert store.set_turn_time_limit_s(600) == 600  # 10 * 60 = 600
    assert store.get_turn_time_limit_s() == 600  # 10 * 60 = 600


def test_value_persists_across_store_instances(engine):
    AppConfigStore(engine=engine).set_turn_time_limit_s(900)  # 15 * 60 = 900
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() == 900  # 15 * 60 = 900


def test_clear_persists_across_store_instances(engine):
    first = AppConfigStore(engine=engine)
    first.set_turn_time_limit_s(900)  # 15 * 60 = 900
    first.set_turn_time_limit_s(None)
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() is None  # cleared


def test_setting_and_clearing_leaves_other_settings_alone(store):
    store.set_budget(25.0)
    store.set_turn_time_limit_s(1200)  # 20 * 60 = 1200
    assert store.get_budget() == pytest.approx(25.0)  # separate setting, unchanged
    store.set_turn_time_limit_s(None)
    assert store.get_budget() == pytest.approx(25.0)  # separate setting, unchanged
