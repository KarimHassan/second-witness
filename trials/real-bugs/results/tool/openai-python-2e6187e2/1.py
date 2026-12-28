import contextlib
import json

import httpx2
import pytest

from openai._client import OpenAI
from openai.lib.responses_tool_runner import ResponsesRunnerTurn, ResponsesToolRunner


def _message(text):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _approval_request():
    return {
        "id": "mcpr_1",
        "type": "mcp_approval_request",
        "server_label": "srv",
        "name": "lookup",
        "arguments": "{}",
    }


def _response(index, output):
    return {
        "id": f"resp_{index}",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-test",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _client(outputs):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        index = len(bodies)
        assert index <= len(outputs), "unexpected extra model request"
        return httpx2.Response(200, json=_response(index, outputs[index - 1]))

    client = OpenAI(
        api_key="test-key",
        base_url="https://example.invalid/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return client, bodies


def _plain_params():
    return {"model": "gpt-test", "input": "hello"}


def _mcp_params():
    return {
        "model": "gpt-test",
        "input": "look it up",
        "tools": [
            {
                "type": "mcp",
                "server_label": "srv",
                "server_url": "https://example.invalid/mcp",
                "require_approval": "always",
            }
        ],
    }


def _approvals(body):
    items = body["input"]
    if isinstance(items, str):
        return []
    return [item for item in items if item.get("type") == "mcp_approval_response"]


def test_turn_without_tool_calls_is_yielded_once_then_iteration_ends():
    client, bodies = _client([[_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _plain_params())

    turn = next(gen)
    assert isinstance(turn, ResponsesRunnerTurn)
    assert len(bodies) == 1  # one complete turn = 1 model request

    with pytest.raises(StopIteration):
        next(gen)
    assert len(bodies) == 1  # no tools to execute, so 1 + 0 requests


def test_turn_is_inspectable_before_approved_tool_can_run():
    client, bodies = _client([[_approval_request()], [_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _mcp_params(), approve_mcp=lambda request: True)

    with contextlib.closing(gen):
        next(gen)
        # Only the initial request: the approval that lets the tool run is not sent yet.
        assert len(bodies) == 1
        assert _approvals(bodies[0]) == []


def test_advancing_sends_approval_and_yields_next_turn():
    client, bodies = _client([[_approval_request()], [_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _mcp_params(), approve_mcp=lambda request: True)

    with contextlib.closing(gen):
        next(gen)
        second = next(gen)

        assert isinstance(second, ResponsesRunnerTurn)
        assert len(bodies) == 2  # initial request + 1 follow-up
        approvals = _approvals(bodies[1])
        assert len(approvals) == 1  # one approval request, one answer
        assert approvals[0]["approval_request_id"] == "mcpr_1"
        assert approvals[0]["approve"] is True

        with pytest.raises(StopIteration):
            next(gen)
        assert len(bodies) == 2


def test_bare_break_leaves_retained_generator_usable():
    client, bodies = _client([[_approval_request()], [_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _mcp_params(), approve_mcp=lambda request: True)

    for _ in gen:
        break
    assert len(bodies) == 1

    assert isinstance(next(gen), ResponsesRunnerTurn)
    assert len(bodies) == 2  # 1 before the break + 1 after resuming
    gen.close()


def test_explicit_close_stops_before_tools_run():
    client, bodies = _client([[_approval_request()], [_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _mcp_params(), approve_mcp=lambda request: True)

    next(gen)
    gen.close()

    with pytest.raises(StopIteration):
        next(gen)
    assert len(bodies) == 1  # closed after turn 1, so no follow-up


def test_contextlib_closing_gives_deterministic_early_exit():
    client, bodies = _client([[_approval_request()], [_message("done")]])
    gen = ResponsesToolRunner().iterate(client, _mcp_params(), approve_mcp=lambda request: True)

    with contextlib.closing(gen):
        for _ in gen:
            break

    with pytest.raises(StopIteration):
        next(gen)
    assert len(bodies) == 1  # closed on leaving the block, so no follow-up


# LOOKS WRONG: the docstring says to use "close/aclose or contextlib.closing/aclosing", but this method returns a synchronous Generator, so only close and contextlib.closing should apply.

# NOT SETTLED: max_steps has no definition here; does it count model responses, rounds of tool execution, or individual tool calls?
# NOT SETTLED: when supply_outputs covers only some of a turn's calls, does the runner execute the omitted calls, or must the caller supply all of them?
