import os
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.live.daily_count import increment_daily_count

# The function persists to its own store. Each test uses a unique, synthetic
# broker name, so it starts from a count of 0 and leaves real brokers' counts
# untouched. A run that crosses the change of day could reset the counts.


def _fresh_broker() -> str:
    return f"testbroker_{uuid.uuid4().hex}"


def test_first_increment_returns_one():
    broker = _fresh_broker()
    assert increment_daily_count(broker) == 1  # 0 + 1 = 1


def test_return_value_is_int():
    result = increment_daily_count(_fresh_broker())
    assert isinstance(result, int)
    assert result == 1  # 0 + 1 = 1


def test_successive_calls_count_up_by_one():
    broker = _fresh_broker()
    results = [increment_daily_count(broker) for _ in range(5)]
    assert results == [1, 2, 3, 4, 5]  # 0 + 1 per call, five calls


def test_brokers_are_counted_independently():
    first, second = _fresh_broker(), _fresh_broker()
    assert increment_daily_count(first) == 1  # first: 0 + 1
    assert increment_daily_count(first) == 2  # first: 1 + 1
    assert increment_daily_count(second) == 1  # second: 0 + 1
    assert increment_daily_count(first) == 3  # first: 2 + 1
    assert increment_daily_count(second) == 2  # second: 1 + 1


def test_distinct_action_ids_each_increment():
    broker = _fresh_broker()
    results = [
        increment_daily_count(broker, action_id=uuid.uuid4().hex) for _ in range(3)
    ]
    assert results == [1, 2, 3]  # 0 + 1 per distinct action, three actions


@pytest.mark.parametrize("n_calls", [2, 20, 100])
def test_concurrent_increments_are_atomic(n_calls):
    broker = _fresh_broker()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: increment_daily_count(broker), range(n_calls)))
    # No lost or duplicated updates: the returned values are exactly 1..n_calls
    assert sorted(results) == list(range(1, n_calls + 1))
    assert increment_daily_count(broker) == n_calls + 1  # n_calls + 1


def test_count_persists_across_processes():
    broker = _fresh_broker()
    assert increment_daily_count(broker) == 1  # 0 + 1
    assert increment_daily_count(broker) == 2  # 1 + 1

    code = (
        "import sys\n"
        "from src.live.daily_count import increment_daily_count\n"
        "print(increment_daily_count(sys.argv[1]))\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p or os.getcwd() for p in sys.path))
    completed = subprocess.run(
        [sys.executable, "-c", code, broker],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        timeout=60,
    )
    assert int(completed.stdout.strip().splitlines()[-1]) == 3  # 2 + 1
    assert increment_daily_count(broker) == 4  # 3 + 1


# NOT SETTLED: the role of `action_id` is undocumented; should a repeated `action_id` for the same broker be counted once (idempotent) or increment again?
# NOT SETTLED: "today" has no stated time zone or reset time; is the day taken in UTC, local time, or the broker's or exchange's trading day?
