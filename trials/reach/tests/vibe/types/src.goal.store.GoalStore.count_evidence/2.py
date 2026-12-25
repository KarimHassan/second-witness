import dataclasses
import enum
import inspect
import types
import typing
from pathlib import Path

import pytest

import src.goal.store as store_module
from src.goal.store import GoalStore

# The outline does not give the fields of EvidenceInput or FileRoots,
# so their required arguments are filled in from their type annotations.
_TEXT_FIELDS = {"text", "summary", "content"}


def _value_for(annotation, tmp_path, label):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Annotated:
        return _value_for(args[0], tmp_path, label)
    if origin is typing.Literal:
        return args[0]
    if origin in (typing.Union, types.UnionType):
        if type(None) in args:
            return None
        return _value_for(args[0], tmp_path, label)
    if origin is not None:
        if origin in (dict,):
            return {}
        if Path in args:
            return origin([tmp_path]) if origin in (list, tuple, set, frozenset) else (tmp_path,)
        if origin in (list, tuple, set, frozenset):
            return origin()
        return ()
    if isinstance(annotation, type):
        if issubclass(annotation, enum.Enum):
            return next(iter(annotation))
        if issubclass(annotation, Path):
            return tmp_path
        if issubclass(annotation, str):
            return label
        if issubclass(annotation, (bool, int, float, list, tuple, dict, set, frozenset)):
            return annotation()
        if dataclasses.is_dataclass(annotation) or hasattr(annotation, "model_fields"):
            return _build(annotation, tmp_path, label)
    return label


def _build(cls, tmp_path, label):
    if typing.get_origin(cls) is not None:
        return _value_for(cls, tmp_path, label)
    hints = typing.get_type_hints(cls.__init__ if not dataclasses.is_dataclass(cls) else cls)
    if hasattr(cls, "model_fields"):
        hints = {name: field.annotation for name, field in cls.model_fields.items()}
    kwargs = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if name in _TEXT_FIELDS:
            kwargs[name] = label
        elif param.default is param.empty:
            kwargs[name] = _value_for(hints.get(name, str), tmp_path, label)
    return cls(**kwargs)


def _new_store(tmp_path):
    return GoalStore(db_path=tmp_path / "goals.db")


def _new_goal(store, session_id="session-a"):
    return store.replace_goal(
        session_id=session_id,
        objective="Assess the thesis",
        criteria=["Check revenue growth"],
    )


def _append(store, tmp_path, goal, label, session_id="session-a", expected_goal_id=None):
    return store.append_evidence(
        roots=_build(store_module.FileRoots, tmp_path, label),
        session_id=session_id,
        goal_id=goal.goal_id,
        expected_goal_id=expected_goal_id or goal.goal_id,
        evidence=_build(store_module.EvidenceInput, tmp_path, label),
    )


def test_new_goal_has_zero_evidence(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    count = store.count_evidence(goal.goal_id)
    assert isinstance(count, int)
    assert count == 0  # no appends: 0 rows


def test_unknown_goal_has_zero_evidence(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    _append(store, tmp_path, goal, "e1")
    assert store.count_evidence("no-such-goal") == 0  # no rows belong to this id


def test_count_increases_by_one_per_append(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    for i in range(3):
        _append(store, tmp_path, goal, f"evidence {i}")
        assert store.count_evidence(goal.goal_id) == i + 1  # i earlier rows + 1


def test_count_is_total_beyond_snapshot_default_limit(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    for i in range(55):
        _append(store, tmp_path, goal, f"evidence {i}")
    assert len(store.list_evidence(goal.goal_id, limit=10)) == 10  # limited listing
    assert store.count_evidence(goal.goal_id) == 55  # total: 55 appends, above 50


def test_count_is_scoped_to_goal_across_sessions(tmp_path):
    store = _new_store(tmp_path)
    first = _new_goal(store, "session-a")
    second = _new_goal(store, "session-b")
    for i in range(2):
        _append(store, tmp_path, first, f"a{i}", "session-a")
    for i in range(4):
        _append(store, tmp_path, second, f"b{i}", "session-b")
    assert store.count_evidence(first.goal_id) == 2  # 2 appends, not 2 + 4
    assert store.count_evidence(second.goal_id) == 4  # 4 appends, not 2 + 4


def test_superseded_goal_keeps_its_own_count(tmp_path):
    store = _new_store(tmp_path)
    old = _new_goal(store)
    for i in range(2):
        _append(store, tmp_path, old, f"old {i}")
    new = _new_goal(store)
    assert store.count_evidence(new.goal_id) == 0  # nothing appended to new goal
    _append(store, tmp_path, new, "new 0")
    assert store.count_evidence(old.goal_id) == 2  # 2 appends before superseding
    assert store.count_evidence(new.goal_id) == 1  # 1 append


def test_rejected_stale_append_is_not_counted(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    _append(store, tmp_path, goal, "accepted")
    with pytest.raises(Exception):
        _append(store, tmp_path, goal, "stale", expected_goal_id="stale-id")
    assert store.count_evidence(goal.goal_id) == 1  # 1 accepted + 0 rejected


def test_deleting_session_removes_only_its_rows(tmp_path):
    store = _new_store(tmp_path)
    first = _new_goal(store, "session-a")
    second = _new_goal(store, "session-b")
    _append(store, tmp_path, first, "a0", "session-a")
    _append(store, tmp_path, second, "b0", "session-b")
    store.delete_session_goals("session-a")
    assert store.count_evidence(first.goal_id) == 0  # its 1 row was deleted
    assert store.count_evidence(second.goal_id) == 1  # other session untouched


def test_count_persists_across_store_instances(tmp_path):
    store = _new_store(tmp_path)
    goal = _new_goal(store)
    for i in range(2):
        _append(store, tmp_path, goal, f"evidence {i}")
    assert _new_store(tmp_path).count_evidence(goal.goal_id) == 2  # 2 stored rows
