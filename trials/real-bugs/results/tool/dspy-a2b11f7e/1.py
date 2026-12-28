import copy
import json

import pytest

import dspy
from dspy.adapters.types.history import History


class QA(dspy.Signature):
    question: str = dspy.InputField()
    history: History = dspy.InputField()
    answer: str = dspy.OutputField()


class MultiField(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    history: History = dspy.InputField()
    reasoning: str = dspy.OutputField()
    answer: str = dspy.OutputField()


TURNS = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "What is the capital of Germany?", "answer": "Berlin"},
]


def role_of(message):
    role = message["role"] if isinstance(message, dict) else message.role
    return getattr(role, "value", role)


def text_of(node):
    """Collect the text of a message, whether it holds a string or a list of parts."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, (list, tuple)):
        return "".join(text_of(item) for item in node)
    for name in ("content", "parts", "text"):
        value = node.get(name) if isinstance(node, dict) else getattr(node, name, None)
        if value is not None and not callable(value):
            return text_of(value)
    return ""


def render(turns, signature=QA, adapter=None):
    adapter = adapter if adapter is not None else dspy.ChatAdapter()
    return History(messages=turns).format(adapter, signature)


def test_returns_a_list():
    assert isinstance(render(TURNS), list)


def test_empty_history_renders_no_messages():
    # 0 recorded turns * 2 messages per turn = 0
    assert render([]) == []


@pytest.mark.parametrize("n_turns", [1, 2, 5])
def test_each_complete_turn_gives_a_user_and_an_assistant_message(n_turns):
    turns = [{"question": f"q-{i}", "answer": f"a-{i}"} for i in range(n_turns)]
    result = render(turns)
    # n_turns * (1 user + 1 assistant) = 2 * n_turns messages
    assert len(result) == 2 * n_turns
    assert [role_of(m) for m in result] == ["user", "assistant"] * n_turns


def test_conversation_order_is_preserved():
    texts = [text_of(m) for m in render(TURNS)]
    # turn 0 -> indices 0, 1; turn 1 -> indices 2, 3
    assert "What is the capital of France?" in texts[0]
    assert "Paris" in texts[1]
    assert "What is the capital of Germany?" in texts[2]
    assert "Berlin" in texts[3]


def test_reversed_history_renders_in_reversed_order():
    texts = [text_of(m) for m in render(list(reversed(TURNS)))]
    # Germany is now turn 0, France turn 1
    assert "Germany" in texts[0]
    assert "Berlin" in texts[1]
    assert "France" in texts[2]
    assert "Paris" in texts[3]


def test_turns_do_not_leak_into_each_other():
    texts = [text_of(m) for m in render(TURNS)]
    assert "Germany" not in texts[0] + texts[1]
    assert "France" not in texts[2] + texts[3]


def test_inputs_and_outputs_are_kept_in_their_own_roles():
    turns = [{"question": "input-marker", "answer": "output-marker"}]
    user, assistant = [text_of(m) for m in render(turns)]
    assert "input-marker" in user
    assert "output-marker" not in user
    assert "output-marker" in assistant
    assert "input-marker" not in assistant


def test_chat_adapter_field_syntax_is_used():
    user, assistant = [text_of(m) for m in render(TURNS[:1])]
    assert "[[ ## question ## ]]" in user
    assert "[[ ## answer ## ]]" in assistant


def test_json_adapter_field_syntax_is_used_for_outputs():
    result = render(TURNS[:1], adapter=dspy.JSONAdapter())
    # 1 turn * 2 messages = 2
    assert len(result) == 2
    assert json.loads(text_of(result[1])) == {"answer": "Paris"}


def test_multiple_fields_are_grouped_by_direction():
    turns = [{"context": "ctx-value", "question": "q-value", "reasoning": "why-value", "answer": "ans-value"}]
    result = render(turns, signature=MultiField)
    # 2 inputs share 1 user message, 2 outputs share 1 assistant message = 2
    assert len(result) == 2
    user, assistant = [text_of(m) for m in result]
    assert "ctx-value" in user and "q-value" in user
    assert "why-value" in assistant and "ans-value" in assistant
    assert "why-value" not in user and "ans-value" not in user
    assert "ctx-value" not in assistant and "q-value" not in assistant


def test_format_does_not_change_the_history():
    history = History(messages=copy.deepcopy(TURNS))
    history.format(dspy.ChatAdapter(), QA)
    assert history.messages == TURNS


def test_format_is_repeatable():
    history = History(messages=copy.deepcopy(TURNS))
    first = history.format(dspy.ChatAdapter(), QA)
    second = history.format(dspy.ChatAdapter(), QA)
    assert [(role_of(m), text_of(m)) for m in first] == [(role_of(m), text_of(m)) for m in second]


# LOOKS WRONG: the capture example calls predict(question=...) with no history, I would expect history=dspy.History(messages=[]), since MySignature declares history as an input field.

# NOT SETTLED: an entry with a missing signature field or an extra key could be skipped, shown with a placeholder, or rejected; how should format render it?
# NOT SETTLED: the documentation names REPL events and a native-tool policy without defining them; which entry keys mark each event type, and what messages should each produce?
