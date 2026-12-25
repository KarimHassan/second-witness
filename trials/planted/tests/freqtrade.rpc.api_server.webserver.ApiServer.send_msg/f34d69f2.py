import copy

import pytest

from freqtrade.enums import RPCMessageType
from freqtrade.rpc.api_server.webserver import ApiServer


# The documentation does not say how the message stream is exposed.
# These tests assume it is the class attribute `ApiServer._message_stream`
# and that publishing means calling its `publish(msg)` method.
class RecordingStream:
    def __init__(self):
        self.published = []

    def publish(self, message):
        self.published.append(message)


@pytest.fixture
def stream(monkeypatch):
    recording = RecordingStream()
    monkeypatch.setattr(ApiServer, "_message_stream", recording)
    return recording


@pytest.fixture
def server():
    # Bypass __new__ and __init__ so that no web server is started.
    return object.__new__(ApiServer)


def test_send_msg_publishes_message_once(server, stream):
    msg = {"type": RPCMessageType.STATUS, "status": "running"}

    server.send_msg(msg)

    # 1 call to send_msg -> 1 published message, equal to the input
    assert stream.published == [{"type": RPCMessageType.STATUS, "status": "running"}]


def test_send_msg_publishes_each_message_in_call_order(server, stream):
    first = {"type": RPCMessageType.STATUS, "status": "first"}
    second = {"type": RPCMessageType.WARNING, "status": "second"}
    third = {"type": RPCMessageType.STARTUP, "status": "third"}

    server.send_msg(first)
    server.send_msg(second)
    server.send_msg(third)

    # 3 calls -> 3 published messages, in the order sent
    assert stream.published == [first, second, third]


def test_send_msg_publishes_repeated_message_each_time(server, stream):
    msg = {"type": RPCMessageType.STATUS, "status": "same"}

    server.send_msg(msg)
    server.send_msg(msg)

    # 2 calls with the same message -> 2 publications
    assert stream.published == [msg, msg]


def test_send_msg_does_not_alter_message(server, stream):
    msg = {"type": RPCMessageType.STATUS, "status": "running"}
    original = copy.deepcopy(msg)

    server.send_msg(msg)

    assert msg == original
    assert stream.published == [original]
