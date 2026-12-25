# Note: these tests write to the function's real persistent store, because the documentation
# gives no way to redirect it. Random broker names avoid touching real brokers' counts,
# but the test entries remain afterwards. Run in an isolated environment.
# The expected counts assume the date does not change during a test.
import importlib
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

import src.live.daily_count as daily_count
from src.live.daily_count import increment_daily_count


def _new_broker():
    return f"pytest-{uuid.uuid4().hex}"


def test_first_increment_returns_one():
    result = increment_daily_count(_new_broker())
    assert isinstance(result, int)
    assert result == 1  # no earlier calls: 0 + 1 = 1


def test_successive_increments_count_up_by_one():
    broker = _new_broker()
    results = [increment_daily_count(broker) for _ in range(5)]
    assert results == [1, 2, 3, 4, 5]  # 0 + 1 per call, five calls


def test_brokers_are_counted_independently():
    first, second = _new_broker(), _new_broker()
    assert increment_daily_count(first) == 1  # first: 0 + 1
    assert increment_daily_count(first) == 2  # first: 1 + 1
    assert increment_daily_count(second) == 1  # second: 0 + 1
    assert increment_daily_count(first) == 3  # first: 2 + 1
    assert increment_daily_count(second) == 2  # second: 1 + 1


def test_distinct_action_ids_each_increment():
    broker = _new_broker()
    results = [increment_daily_count(broker, action_id=uuid.uuid4().hex) for _ in range(3)]
    assert results == [1, 2, 3]  # three different actions: 1, 1+1, 2+1


def test_count_persists_across_module_reload():
    broker = _new_broker()
    assert increment_daily_count(broker) == 1  # 0 + 1
    assert increment_daily_count(broker) == 2  # 1 + 1
    reloaded = importlib.reload(daily_count)
    assert reloaded.increment_daily_count(broker) == 3  # persisted 2 + 1


@pytest.mark.parametrize("workers", [2, 8])
def test_concurrent_increments_are_not_lost(workers):
    broker = _new_broker()
    calls = 40
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: increment_daily_count(broker), range(calls)))
    assert sorted(results) == list(range(1, calls + 1))  # each of 1..40 exactly once
    assert increment_daily_count(broker) == 41  # 40 + 1


# NOT SETTLED: the effect of a repeated action_id is unstated; should a second call with the same id increment again or return the count unchanged?
# NOT SETTLED: "today" has no stated time zone or cutoff; does the day roll over at UTC midnight, local midnight, or the broker's trading-session boundary?
