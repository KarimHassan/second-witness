import sys

import pytest
from sqlalchemy import MetaData, create_engine
from sqlalchemy.pool import StaticPool

from backend.db.app_config_store import AppConfigStore


def _create_schema(engine):
    """Create any tables declared by the imported backend modules (idempotent)."""
    found = {}
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "backend" or name.startswith("backend.")):
            continue
        for obj in list(vars(module).values()):
            if isinstance(obj, MetaData):
                found[id(obj)] = obj
            elif isinstance(obj, type) and isinstance(getattr(obj, "metadata", None), MetaData):
                found[id(obj.metadata)] = obj.metadata
    for metadata in found.values():
        metadata.create_all(engine)


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _create_schema(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def store(engine):
    return AppConfigStore(engine=engine)


@pytest.mark.parametrize(
    "seconds",
    [
        600,   # 10 min * 60 = 600
        1800,  # 30 min * 60 = 1800
        3600,  # 60 min * 60 = 3600
    ],
)
def test_set_returns_and_persists_value(store, seconds):
    assert store.set_turn_time_limit_s(seconds) == seconds
    assert store.get_turn_time_limit_s() == seconds


def test_zero_means_no_limit_and_is_stored_as_zero(store):
    result = store.set_turn_time_limit_s(0)
    assert result == 0  # 0 = no limit, a stored choice
    assert result is not None
    stored = store.get_turn_time_limit_s()
    assert stored == 0
    assert stored is not None  # distinct from unset


def test_none_clears_stored_value(store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    assert store.set_turn_time_limit_s(None) is None  # cleared, so nothing is stored
    assert store.get_turn_time_limit_s() is None  # unset


def test_none_clears_stored_zero(store):
    store.set_turn_time_limit_s(0)
    assert store.set_turn_time_limit_s(None) is None
    assert store.get_turn_time_limit_s() is None


def test_none_when_already_unset(store):
    assert store.set_turn_time_limit_s(None) is None
    assert store.get_turn_time_limit_s() is None


def test_later_value_replaces_earlier_one(store):
    store.set_turn_time_limit_s(600)  # 10 * 60 = 600
    assert store.set_turn_time_limit_s(3600) == 3600  # 60 * 60 = 3600
    assert store.get_turn_time_limit_s() == 3600
    assert store.set_turn_time_limit_s(0) == 0  # replaced by "no limit"
    assert store.get_turn_time_limit_s() == 0


def test_value_can_be_set_again_after_clearing(store):
    store.set_turn_time_limit_s(600)
    store.set_turn_time_limit_s(None)
    assert store.set_turn_time_limit_s(1800) == 1800  # 30 * 60 = 1800
    assert store.get_turn_time_limit_s() == 1800


def test_value_is_visible_to_a_new_store_on_same_engine(engine, store):
    store.set_turn_time_limit_s(1800)  # 30 * 60 = 1800
    assert AppConfigStore(engine=engine).get_turn_time_limit_s() == 1800


def test_setting_and_clearing_leaves_other_settings_alone(store):
    store.set_flag("example_flag", True)
    store.set_budget(25.0)

    store.set_turn_time_limit_s(600)
    assert store.get_flag("example_flag") is True
    assert store.get_budget() == pytest.approx(25.0)  # stored 25 USD

    store.set_turn_time_limit_s(None)
    assert store.get_flag("example_flag") is True
    assert store.get_budget() == pytest.approx(25.0)  # still 25 USD


# NOT SETTLED: the documentation gives no minimum or maximum for a positive limit; should values such as 600 to 3600 always be stored unchanged, as these tests assume, or is there a clamp?
