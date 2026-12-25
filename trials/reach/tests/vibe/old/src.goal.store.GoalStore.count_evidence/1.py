import dataclasses
import enum
import inspect
import types
import typing
from unittest.mock import MagicMock

import pytest

import src.goal.store as store_module
from src.goal.store import GoalStore


def _value_for(annotation, name, index):
    """Build a plausible value for a required EvidenceInput field."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return args[0]
    if origin in (typing.Union, getattr(types, "UnionType", typing.Union)):
        if type(None) in args:
            return None
        return _value_for(args[0], name, index)
    if origin in (list, tuple, dict, set):
        return origin()
    if inspect.isclass(annotation):
        if issubclass(annotation, enum.Enum):
            return next(iter(annotation))
        if annotation in (int, float, bool, list, tuple, dict, set):
            return annotation()
    return f"{name}-{index}"


def _evidence(index):
    cls = store_module.EvidenceInput
    try:
        hints = typing.get_type_hints(cls)
    except Exception:
        hints = {}
    kwargs = {}
    for name, param in inspect.signature(cls).parameters.items():
        required = param.default is inspect.Parameter.empty
        if dataclasses.is_dataclass(cls):
            field = cls.__dataclass_fields__.get(name)
            if field is not None:
                required = (
                    field.default is dataclasses.MISSING
                    and field.default_factory is dataclasses.MISSING
                )
        # Text-like fields are made distinct so that each append is a new record.
        if name in ("text", "summary", "content", "note"):
            kwargs[name] = f"observation number {index}"
        elif required:
            kwargs[name] = _value_for(hints.get(name, str), name, index)
    return cls(**kwargs)


def _new_goal(store, session_id="session-a", objective="Review the thesis"):
    return store.replace_goal(
        session_id=session_id, objective=objective, criteria=["criterion one"]
    )


def _append(store, goal, session_id, index):
    return store.append_evidence(
        roots=MagicMock(),
        session_id=session_id,
        goal_id=goal.goal_id,
        expected_goal_id=goal.goal_id,
        evidence=_evidence(index),
    )


@pytest.fixture
def store(tmp_path):
    return GoalStore(db_path=tmp_path / "goals.db")


def test_new_goal_has_zero_evidence(store):
    goal = _new_goal(store)
    count = store.count_evidence(goal.goal_id)
    assert isinstance(count, int)
    assert count == 0  # 0 appends


def test_unknown_goal_has_zero_evidence(store):
    goal = _new_goal(store)
    _append(store, goal, "session-a", 0)
    assert store.count_evidence("no-such-goal") == 0  # no rows belong to this id


def test_count_increases_by_one_per_append(store):
    goal = _new_goal(store)
    for i in range(3):
        _append(store, goal, "session-a", i)
        assert store.count_evidence(goal.goal_id) == i + 1  # i earlier + 1 new


def test_count_is_total_beyond_snapshot_default_limit(store):
    goal = _new_goal(store)
    for i in range(57):
        _append(store, goal, "session-a", i)
    assert store.count_evidence(goal.goal_id) == 57  # 57 appends, above the limit of 50


def test_count_unaffected_by_limited_listing(store):
    goal = _new_goal(store)
    for i in range(5):
        _append(store, goal, "session-a", i)
    assert len(store.list_evidence(goal.goal_id, limit=2)) == 2  # min(2, 5)
    assert store.count_evidence(goal.goal_id) == 5  # 5 appends


def test_count_is_per_goal_across_sessions(store):
    goal_a = _new_goal(store, "session-a")
    goal_b = _new_goal(store, "session-b")
    for i in range(2):
        _append(store, goal_a, "session-a", i)
    for i in range(4):
        _append(store, goal_b, "session-b", 10 + i)
    assert store.count_evidence(goal_a.goal_id) == 2  # 2 appends to A
    assert store.count_evidence(goal_b.goal_id) == 4  # 4 appends to B


def test_superseded_goal_keeps_its_own_count(store):
    old = _new_goal(store, objective="First objective")
    for i in range(2):
        _append(store, old, "session-a", i)
    new = _new_goal(store, objective="Second objective")
    assert store.count_evidence(new.goal_id) == 0  # nothing appended to new goal
    _append(store, new, "session-a", 2)
    assert store.count_evidence(new.goal_id) == 1  # 0 + 1
    assert store.count_evidence(old.goal_id) == 2  # 2 appends before superseding


def test_rejected_stale_append_is_not_counted(store):
    goal = _new_goal(store)
    _append(store, goal, "session-a", 0)
    with pytest.raises(Exception):
        store.append_evidence(
            roots=MagicMock(),
            session_id="session-a",
            goal_id=goal.goal_id,
            expected_goal_id="stale-goal-id",
            evidence=_evidence(1),
        )
    assert store.count_evidence(goal.goal_id) == 1  # 1 accepted + 0 rejected


def test_deleting_session_goals_resets_only_that_session(store):
    goal_a = _new_goal(store, "session-a")
    goal_b = _new_goal(store, "session-b")
    _append(store, goal_a, "session-a", 0)
    _append(store, goal_b, "session-b", 1)
    store.delete_session_goals("session-a")
    assert store.count_evidence(goal_a.goal_id) == 0  # 1 row - 1 deleted
    assert store.count_evidence(goal_b.goal_id) == 1  # other session untouched


def test_count_persists_across_store_instances(tmp_path):
    path = tmp_path / "goals.db"
    first = GoalStore(db_path=path)
    goal = _new_goal(first)
    for i in range(3):
        _append(first, goal, "session-a", i)
    second = GoalStore(db_path=path)
    assert second.count_evidence(goal.goal_id) == 3  # 3 appends stored in the database
