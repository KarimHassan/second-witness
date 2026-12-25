import asyncio

from src.channels.bus.queue import MessageBus

# The bus is documented only as passing messages along, so opaque objects
# stand in for OutboundMessage and InboundMessage.


def test_new_bus_has_no_pending_outbound_messages():
    async def scenario():
        bus = MessageBus()
        assert bus.outbound_size == 0  # nothing published: 0 - 0 = 0

    asyncio.run(scenario())


def test_each_outbound_publish_adds_one_pending_message():
    async def scenario():
        bus = MessageBus()
        for expected in range(1, 6):  # after k publishes: k - 0 = k
            await bus.publish_outbound(object())
            assert bus.outbound_size == expected

    asyncio.run(scenario())


def test_each_outbound_consume_removes_one_pending_message():
    async def scenario():
        bus = MessageBus()
        for _ in range(4):
            await bus.publish_outbound(object())
        for expected in (3, 2, 1, 0):  # 4 - 1, 4 - 2, 4 - 3, 4 - 4
            await bus.consume_outbound()
            assert bus.outbound_size == expected

    asyncio.run(scenario())


def test_interleaved_publish_and_consume():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        await bus.consume_outbound()
        assert bus.outbound_size == 1  # 2 - 1 = 1
        await bus.publish_outbound(object())
        await bus.publish_outbound(object())
        assert bus.outbound_size == 3  # 4 - 1 = 3

    asyncio.run(scenario())


def test_same_message_published_twice_counts_twice():
    async def scenario():
        bus = MessageBus()
        msg = object()
        await bus.publish_outbound(msg)
        await bus.publish_outbound(msg)
        assert bus.outbound_size == 2  # two pending entries: 1 + 1 = 2

    asyncio.run(scenario())


def test_inbound_traffic_does_not_change_outbound_size():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        for _ in range(3):
            await bus.publish_inbound(object())
        assert bus.outbound_size == 1  # 1 outbound + 0 * 3 inbound = 1
        await bus.consume_inbound()
        assert bus.outbound_size == 1  # inbound consume removes 0 outbound

    asyncio.run(scenario())


def test_message_taken_by_waiting_consumer_is_no_longer_pending():
    async def scenario():
        bus = MessageBus()
        consumer = asyncio.create_task(bus.consume_outbound())
        await asyncio.sleep(0)  # let the consumer start waiting
        assert bus.outbound_size == 0  # a waiting consumer is not a message
        msg = object()
        await bus.publish_outbound(msg)
        assert await asyncio.wait_for(consumer, timeout=1) is msg
        assert bus.outbound_size == 0  # 1 published - 1 consumed = 0

    asyncio.run(scenario())


def test_separate_buses_count_independently():
    async def scenario():
        first = MessageBus()
        second = MessageBus()
        await first.publish_outbound(object())
        await first.publish_outbound(object())
        assert first.outbound_size == 2  # 2 - 0 = 2
        assert second.outbound_size == 0  # nothing published on this bus

    asyncio.run(scenario())


def test_reading_size_does_not_consume_messages():
    async def scenario():
        bus = MessageBus()
        await bus.publish_outbound(object())
        assert bus.outbound_size == 1  # 1 - 0 = 1
        assert bus.outbound_size == 1  # reading again removes nothing

    asyncio.run(scenario())
