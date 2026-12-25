import asyncio

import pytest

from src.channels.bus.queue import MessageBus


# The bus only transports messages, so unique placeholder objects are enough.
def run(coro):
    return asyncio.run(coro)


def test_new_bus_has_no_pending_outbound():
    async def scenario():
        bus = MessageBus()
        assert bus.outbound_size == 0  # 0 published - 0 consumed = 0

    run(scenario())


@pytest.mark.parametrize("count", [1, 2, 7, 100])
def test_outbound_size_counts_published_messages(count):
    async def scenario():
        bus = MessageBus()
        for i in range(count):
            await bus.publish_outbound(object())
            assert bus.outbound_size == i + 1  # (i + 1) published - 0 consumed

    run(scenario())


def test_outbound_size_decreases_as_messages_are_consumed():
    async def scenario():
        bus = MessageBus()
        for _ in range(4):
            await bus.publish_outbound(object())
        for expected in (3, 2, 1, 0):  # 4-1=3, 4-2=2, 4-3=1, 4-4=0
            await bus.consume_outbound()
            assert bus.outbound_size == expected

    run(scenario())


def test_outbound_size_with_interleaved_publish_and_consume():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        assert bus.outbound_size == 2  # 0 + 1 + 1 = 2
        await bus.consume_outbound()
        assert bus.outbound_size == 1  # 2 - 1 = 1
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        assert bus.outbound_size == 3  # 1 + 1 + 1 = 3
        await bus.consume_outbound()
        assert bus.outbound_size == 2  # 3 - 1 = 2

    run(scenario())


def test_same_message_published_twice_is_two_pending():
    async def scenario():
        bus = MessageBus()
        msg = object()
        await bus.publish_outbound(msg)
        await bus.publish_outbound(msg)
        assert bus.outbound_size == 2  # 2 publications - 0 consumed = 2

    run(scenario())


def test_reading_outbound_size_does_not_consume():
    async def scenario():
        bus = MessageBus()
        msg = object()
        await bus.publish_outbound(msg)
        assert bus.outbound_size == 1  # 1 - 0 = 1
        assert bus.outbound_size == 1  # reading again removes nothing
        assert await asyncio.wait_for(bus.consume_outbound(), timeout=1) is msg
        assert bus.outbound_size == 0  # 1 - 1 = 0

    run(scenario())


def test_inbound_traffic_does_not_change_outbound_size():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        for _ in range(3):
            await bus.publish_inbound(object())
        assert bus.outbound_size == 1  # 1 outbound; 3 inbound do not count
        await bus.consume_inbound()
        assert bus.outbound_size == 1  # consuming inbound removes no outbound

    run(scenario())


def test_waiting_consumer_leaves_nothing_pending_after_delivery():
    async def scenario():
        bus = MessageBus()
        task = asyncio.create_task(bus.consume_outbound())
        await asyncio.sleep(0)  # let the consumer start waiting
        assert bus.outbound_size == 0  # a waiting consumer is not a message
        msg = object()
        await bus.publish_outbound(msg)
        assert await asyncio.wait_for(task, timeout=1) is msg
        assert bus.outbound_size == 0  # 1 published - 1 consumed = 0

    run(scenario())


def test_outbound_size_is_independent_between_buses():
    async def scenario():
        first = MessageBus()
        second = MessageBus()
        await first.publish_outbound(object())
        assert first.outbound_size == 1  # 1 published to this bus
        assert second.outbound_size == 0  # 0 published to this bus

    run(scenario())
