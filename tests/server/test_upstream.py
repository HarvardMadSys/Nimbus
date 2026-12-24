"""The upstream against a mock transport: chunk parsing, counting a chunk's tokens
with or without a running output count, usage, and abort by closing; and over its
own connections to a local server: the request written as its stream starts,
connections kept between responses, a spare opened for the next stream,
connections kept ready ahead of a burst, opened again when the server closes one,
and not retried at once when they fail to open, aborts, a post's reply read whole,
error statuses, a connection the server closed while idle, and a response that
stays open past [DONE]."""

from __future__ import annotations

import asyncio
import json
import socket
import unittest
from contextlib import aclosing
from typing import Self

import httpx
import numpy as np

from llm_nimbus.server.upstream import (
    Chunk,
    Upstream,
    UpstreamError,
    Usage,
    parse_event,
    tokens_in,
)
from tests.server.fixtures import sse


def mock_endpoint(events: list[dict]) -> Upstream:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, content=sse(events), headers={"content-type": "text/event-stream"}
        )

    http = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://engine"
    )
    endpoint = Upstream("http://engine", http=http)
    endpoint.seen = seen  # type: ignore[attr-defined]
    return endpoint


COMPLETION_EVENTS = [
    {"choices": [{"index": 0, "text": "Hel", "finish_reason": None}]},
    {"choices": [{"index": 0, "text": "lo", "finish_reason": None}]},
    {"choices": [{"index": 0, "text": "", "finish_reason": "length"}]},
    {
        "choices": [],
        "usage": {
            "prompt_tokens": 400,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 384},
        },
    },
]


class Streams(unittest.TestCase):
    def test_parses_text_finish_and_usage_and_sends_stream_flags(self) -> None:
        endpoint = mock_endpoint(COMPLETION_EVENTS)

        async def run():
            return [
                c
                async for c in endpoint.stream(
                    "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 3}
                )
            ]

        chunks = asyncio.run(run())
        self.assertEqual("".join(c.text for c in chunks), "Hello")
        self.assertEqual([c.finish_reason for c in chunks][2], "length")
        usage = chunks[-1].usage
        self.assertEqual(
            (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens),
            (400, 3, 384),
        )
        request = endpoint.seen[0]
        self.assertEqual(request.headers["content-type"], "application/json")
        sent = json.loads(request.content)
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["stream_options"], {"include_usage": True})

    def test_an_error_status_through_a_client_raises_with_its_status(self) -> None:
        """A refusal, as a rate-limited provider sends, keeps its status, which the
        router reads, whether the stream goes through a client or not."""
        endpoint = Upstream(
            "http://provider/v1",
            http=httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(429, text="slow down")
                ),
                base_url="http://provider/v1",
            ),
        )

        async def run():
            with self.assertRaises(UpstreamError) as caught:
                async for _ in endpoint.stream("/completions", {"prompt": [1]}):
                    pass
            return caught.exception

        error = asyncio.run(run())
        self.assertEqual(error.status, 429)
        self.assertIn("slow down", str(error))

    def test_chat_deltas_parse_too(self) -> None:
        chunk = parse_event(
            json.dumps(
                {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]}
            ).encode(),
            0.0,
        )
        self.assertEqual(
            (chunk.text, chunk.finish_reason, chunk.usage), ("Hi", None, None)
        )

    def test_a_reasoning_delta_is_reasoning_under_either_name(self) -> None:
        for name in ("reasoning_content", "reasoning"):
            chunk = parse_event(
                json.dumps({"choices": [{"delta": {name: "Hm"}}]}).encode(), 0.0
            )
            self.assertEqual((chunk.text, chunk.reasoning), ("", "Hm"))

    def test_a_tool_call_delta_carries_output(self) -> None:
        """A provider's call carries no text, but its pieces are output tokens."""
        call = {"index": 0, "function": {"arguments": '{"a"'}}
        chunk = parse_event(
            json.dumps({"choices": [{"delta": {"tool_calls": [call]}}]}).encode(), 0.0
        )
        plain = parse_event(
            json.dumps({"choices": [{"delta": {"content": "Hi"}}]}).encode(), 0.0
        )
        self.assertEqual((chunk.text, chunk.calls, plain.calls), ("", True, False))

    def test_closing_the_iterator_stops_the_stream(self) -> None:
        endpoint = mock_endpoint(COMPLETION_EVENTS)

        async def run():
            stream = endpoint.stream("/v1/completions", {"prompt": [1]})
            first = await stream.__anext__()
            await stream.aclose()
            return first

        self.assertEqual(asyncio.run(run()).text, "Hel")


def chunk(
    text: str = "", finish: str | None = None, output: int | None = None
) -> Chunk:
    usage = None if output is None else Usage(7, output)
    return Chunk(text, finish, usage, 0.0, b"", has_choice=True, generated=output)


class LineSeparators(unittest.TestCase):
    def test_text_holding_a_unicode_line_separator_stays_one_event(self) -> None:
        """JSON may carry U+2028 and NEL raw; only a line feed ends an event."""
        events = [
            {"choices": [{"index": 0, "text": "a\u2028b\x85c", "finish_reason": None}]}
        ]

        async def run():
            body = json.dumps(events[0], ensure_ascii=False).encode()
            content = b"data: " + body + b"\n\ndata: [DONE]\n\n"
            upstream = Upstream(
                "http://engine",
                http=httpx.AsyncClient(
                    transport=httpx.MockTransport(
                        lambda request: httpx.Response(200, content=content)
                    ),
                    base_url="http://engine",
                ),
            )
            chunks = [
                c async for c in upstream.stream("/v1/completions", {"prompt": [1]})
            ]
            await upstream.aclose()
            return chunks

        chunks = asyncio.run(run())
        self.assertEqual([c.text for c in chunks], ["a\u2028b\x85c"])


class TokenCounts(unittest.TestCase):
    def test_the_running_output_count_counts_a_merged_chunk(self) -> None:
        self.assertEqual(tokens_in(chunk("abc", output=4), counted=1), 3)

    def test_a_chunk_that_only_closes_the_stream_counts_none(self) -> None:
        self.assertEqual(tokens_in(chunk(finish="stop", output=2), counted=2), 0)
        self.assertEqual(tokens_in(chunk(finish="stop"), counted=2), 0)

    def test_without_a_count_each_chunk_with_a_choice_is_one_token(self) -> None:
        # An engine may withhold the text of an incomplete character.
        self.assertEqual(tokens_in(chunk(""), counted=0), 1)
        self.assertEqual(tokens_in(chunk("!", finish="length"), counted=2), 1)

    def test_per_token_timings_count_tokens_that_sent_no_chunk(self) -> None:
        """llama-server sends no chunk for a token that ends inside a character,
        so an emoji split across two tokens arrives as one chunk; with
        timings_per_token, every chunk carries the tokens generated so far."""
        events = [
            {"choices": [{"text": "\n", "finish_reason": None}]},
            {"choices": [{"text": "🎉", "finish_reason": None}]},
            {"choices": [{"text": "", "finish_reason": "length"}]},
        ]
        counts = (1, 3, 3)
        counted = 0
        produced = []
        for event, count in zip(events, counts):
            event["timings"] = {"cache_n": 0, "predicted_n": count}
            parsed = parse_event(json.dumps(event).encode(), 0.0)
            produced.append(tokens_in(parsed, counted))
            counted += produced[-1]
        self.assertEqual(produced, [1, 2, 0])


def event_stream(events: list[dict], end: bool = True) -> bytes:
    """A chunked event-stream response carrying the events and [DONE], and its
    last chunk unless end is false, which keeps the response open."""
    body = sse(events)
    response = (
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
        b"transfer-encoding: chunked\r\n\r\n"
        + f"{len(body):x}\r\n".encode()
        + body
        + b"\r\n"
    )
    return response + b"0\r\n\r\n" if end else response


class Server:
    """A local HTTP/1.1 server: answer gives the reply to the nth request on a
    connection, counting from 1, given its body, or None to close the connection
    unanswered. The server records each request's body and the connection it
    came on, counting from 1."""

    def __init__(self, answer) -> None:
        self.answer = answer
        self.connections = 0
        self.closed_by_client = 0
        self.requests: list[tuple[dict, int]] = []
        self.writers: dict[int, asyncio.StreamWriter] = {}

    async def __aenter__(self) -> Self:
        self.server = await asyncio.start_server(self.serve, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.server.sockets[0].getsockname()[1]}"
        return self

    async def __aexit__(self, *exc) -> None:
        # Keep the listener open while the writers close so a spare connection
        # already accepted by the loop can attach to the server.
        async with self.server:
            writers = tuple(self.writers.values())
            for writer in writers:
                writer.close()
            await asyncio.gather(*(writer.wait_closed() for writer in writers))

    def close(self, connection: int) -> None:
        """Close a connection, as a server closes one it kept idle long enough."""
        self.writers.pop(connection).close()

    async def serve(self, reader, writer) -> None:
        self.connections += 1
        connection = self.connections
        self.writers[connection] = writer
        served = 0
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    int(line.split(b":")[1])
                    for line in head.split(b"\r\n")
                    if line.lower().startswith(b"content-length:")
                )
                body = json.loads(await reader.readexactly(length))
                self.requests.append((body, connection))
                served += 1
                reply = self.answer(served, body)
                if reply is None:
                    return
                writer.write(reply)
                await writer.drain()
        except asyncio.IncompleteReadError:
            if connection in self.writers:
                self.closed_by_client += 1
        finally:
            writer.close()


async def read_all(upstream: Upstream, **body) -> list[Chunk]:
    return [
        c async for c in upstream.stream("/v1/completions", {"prompt": [1], **body})
    ]


async def until(condition, timeout_s: float = 2.0) -> None:
    """Wait for what the loop's callbacks bring about."""
    async with asyncio.timeout(timeout_s):
        while not condition():
            await asyncio.sleep(0.005)


class OwnConnections(unittest.TestCase):
    def test_compact_and_caller_supplied_ids_reach_the_engine_as_json_arrays(self):
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS)
            ) as server:
                upstream = Upstream(server.url)
                async with aclosing(upstream):
                    await read_all(
                        upstream, prompt=np.array([0, 2**32 - 1], dtype=np.uint32)
                    )
                    await read_all(upstream, prompt=[1, 2**64 - 1])
                return [body["prompt"] for body, _ in server.requests]

        self.assertEqual(asyncio.run(run()), [[0, 2**32 - 1], [1, 2**64 - 1]])

    def test_streams_parse_and_share_one_kept_connection(self) -> None:
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS)
            ) as server:
                upstream = Upstream(server.url)
                first = await read_all(upstream)
                second = await read_all(upstream)
                await upstream.aclose()
                return server, first, second

        server, first, second = asyncio.run(run())
        self.assertEqual("".join(c.text for c in first), "Hello")
        self.assertEqual(first[-1].usage.cached_tokens, 384)
        self.assertEqual(len(second), len(first))
        (body, connection), (_, again) = server.requests
        self.assertEqual(connection, again)
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})

    async def check_immediate_write(self, upstream: Upstream) -> None:
        """Check the write in the stream's first turn. The kernel can deliver
        the bytes to the server any number of event loop turns later."""
        order = []
        stream = upstream.stream(
            "/v1/completions", {"prompt": [2]}, sent=lambda _: order.append("sent")
        )
        asyncio.get_running_loop().call_soon(order.append, "next turn")
        async with aclosing(stream):
            await anext(stream)
        self.assertEqual(order, ["sent", "next turn"])

    def test_a_request_is_written_as_its_stream_starts(self) -> None:
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS)
            ) as server:
                upstream = Upstream(server.url)
                await read_all(upstream)
                await self.check_immediate_write(upstream)
                await upstream.aclose()
                return server.requests

        (first, connection), (second, again) = asyncio.run(run())
        self.assertEqual((first["prompt"], second["prompt"]), ([1], [2]))
        self.assertEqual(connection, again)

    def test_a_stream_that_empties_the_pool_leaves_a_spare(self) -> None:
        """Dispatches in a burst outrun the connections streams give back, so the
        stream that takes the last one has another opened, which the next stream
        finds waiting: its request is written as it starts."""

        def answer(n: int, body: dict) -> bytes:
            # The first stream runs on while the next starts.
            return event_stream(COMPLETION_EVENTS, end=body["prompt"] != [1])

        async def run():
            async with Server(answer) as server:
                upstream = Upstream(server.url)
                first = upstream.stream("/v1/completions", {"prompt": [1]})
                async with aclosing(first):
                    await anext(first)
                    await until(lambda: server.connections >= 2 and upstream.idle)
                    opened = server.connections
                    await self.check_immediate_write(upstream)
                await upstream.aclose()
                return opened, server.requests

        opened, requests = asyncio.run(run())
        self.assertEqual(opened, 2)
        self.assertEqual([connection for _, connection in requests], [1, 2])

    def test_connections_kept_ready_carry_a_burst_of_streams(self) -> None:
        """Streams that start together, as at a shared cutoff, go on connections
        opened before they started, none on one opened on its way out."""

        async def run():
            # The responses stay open, so each stream holds its connection.
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS, end=False)
            ) as server:
                upstream = Upstream(server.url)
                upstream.keep_ready(3)
                await until(lambda: len(upstream.idle) == 3)
                streams = [
                    upstream.stream("/v1/completions", {"prompt": [i]})
                    for i in range(3)
                ]
                await asyncio.gather(*(stream.__anext__() for stream in streams))
                for stream in streams:
                    await stream.aclose()
                await upstream.aclose()
                return server.requests

        requests = asyncio.run(run())
        self.assertEqual(sorted(connection for _, connection in requests), [1, 2, 3])

    def test_a_ready_connection_the_server_closes_is_opened_again(self) -> None:
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS)
            ) as server:
                upstream = Upstream(server.url)
                upstream.keep_ready(2)
                await until(lambda: len(upstream.idle) == 2)
                server.close(1)
                await until(lambda: server.connections == 3)
                await until(lambda: len(upstream.idle) == 2)
                chunks = await read_all(upstream)
                await upstream.aclose()
                return chunks, server.requests

        chunks, requests = asyncio.run(run())
        self.assertEqual(len(chunks), len(COMPLETION_EVENTS))
        self.assertNotEqual(requests[0][1], 1)

    def test_a_connection_that_fails_to_open_waits_before_the_next(self) -> None:
        """A pool that cannot connect tries OPENING connections, then none until
        RETRY_S has passed, however often it is asked for more."""

        async def run():
            # A port nothing listens on refuses connections.
            closed = socket.create_server(("127.0.0.1", 0))
            port = closed.getsockname()[1]
            closed.close()
            upstream = Upstream(f"http://127.0.0.1:{port}")
            upstream.RETRY_S = 0.2
            tries = [0]
            connect = upstream._connect

            async def counted():
                tries[0] += 1
                return await connect()

            upstream._connect = counted
            upstream.keep_ready(10)
            await until(lambda: not upstream.opening)
            upstream.keep_ready(10)
            await asyncio.sleep(0.05)
            first = tries[0]
            await asyncio.sleep(0.2)
            upstream.keep_ready(10)
            await until(lambda: not upstream.opening)
            await upstream.aclose()
            return first, tries[0]

        first, later = asyncio.run(run())
        self.assertEqual((first, later), (Upstream.OPENING, 2 * Upstream.OPENING))

    def test_a_post_reads_its_whole_reply_and_keeps_its_connection(self) -> None:
        """An abort goes on a connection of the pool, as a stream does, and its
        reply read whole frees the connection for the next request."""

        def answer(n: int, body: dict) -> bytes:
            if body.get("rid") == "gone":
                return b"HTTP/1.1 404 Not Found\r\ncontent-length: 7\r\n\r\nno such"
            if "rid" in body:
                return b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}"
            return event_stream(COMPLETION_EVENTS)

        async def run():
            async with Server(answer) as server:
                upstream = Upstream(server.url)
                # No spare, so a request can go only on a connection kept.
                upstream.OPENING = 0
                await upstream.post("/abort_request", {"rid": "a"})
                with self.assertRaises(UpstreamError) as caught:
                    await upstream.post("/abort_request", {"rid": "gone"})
                chunks = await read_all(upstream)
                await upstream.aclose()
                return str(caught.exception), chunks, server

        message, chunks, server = asyncio.run(run())
        self.assertIn("404", message)
        self.assertEqual(len(chunks), len(COMPLETION_EVENTS))
        self.assertEqual(server.connections, 1)
        self.assertEqual(
            [body for body, _ in server.requests[:2]], [{"rid": "a"}, {"rid": "gone"}]
        )

    def test_closing_a_stream_closes_its_connection(self) -> None:
        async def run():
            # The response stays open, as one still generating does.
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS[:1], end=False)
            ) as server:
                upstream = Upstream(server.url)
                stream = upstream.stream("/v1/completions", {"prompt": [1]})
                first = await stream.__anext__()
                await stream.aclose()
                for _ in range(100):
                    if server.closed_by_client:
                        break
                    await asyncio.sleep(0.01)
                await upstream.aclose()
                return first, server.closed_by_client

        first, closed = asyncio.run(run())
        self.assertEqual((first.text, closed), ("Hel", 1))

    def test_an_error_status_raises_with_its_body(self) -> None:
        def answer(n: int, body: dict) -> bytes:
            if n == 1:
                return (
                    b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 10\r\n\r\n"
                    b"overloaded"
                )
            return event_stream(COMPLETION_EVENTS)

        async def run():
            async with Server(answer) as server:
                upstream = Upstream(server.url)
                with self.assertRaises(UpstreamError) as caught:
                    await read_all(upstream)
                again = await read_all(upstream)
                await upstream.aclose()
                return caught.exception, again, server.requests

        error, again, requests = asyncio.run(run())
        self.assertEqual(error.status, 503)
        self.assertIn("overloaded", str(error))
        # The error's connection carries the next request.
        self.assertEqual(len(again), len(COMPLETION_EVENTS))
        self.assertEqual(requests[0][1], requests[1][1])

    def test_a_kept_connection_the_server_closed_is_sent_again_once(self) -> None:
        """A server may close a kept connection as a request goes out on it; the
        request goes again on a new connection."""

        def answer(n: int, body: dict) -> bytes | None:
            return event_stream(COMPLETION_EVENTS) if n == 1 else None

        async def run():
            async with Server(answer) as server:
                upstream = Upstream(server.url)
                await read_all(upstream)
                again = await read_all(upstream)
                await upstream.aclose()
                return again, server

        again, server = asyncio.run(run())
        self.assertEqual("".join(c.text for c in again), "Hello")
        # Answered, dropped on the same connection, then answered on another.
        first, dropped, retried = (connection for _, connection in server.requests)
        self.assertEqual(dropped, first)
        self.assertNotEqual(retried, dropped)

    def test_a_stream_ends_at_done_though_its_response_stays_open(self) -> None:
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS, end=False)
            ) as server:
                upstream = Upstream(server.url)
                upstream.OPENING = 0  # Count just the two streams' connections.
                upstream.END_TIMEOUT_S = 0.05
                chunks = await read_all(upstream)
                await until(lambda: server.closed_by_client == 1)
                again = await read_all(upstream)
                # Close immediately, before the task waiting for the HTTP end runs.
                await upstream.aclose()
                await until(lambda: server.closed_by_client == 2)
                return chunks, again, server.requests

        chunks, again, requests = asyncio.run(run())
        self.assertEqual(len(chunks), len(COMPLETION_EVENTS))
        self.assertEqual(len(again), len(COMPLETION_EVENTS))
        self.assertNotEqual(requests[0][1], requests[1][1])

    def test_a_sent_guard_that_raises_writes_no_request(self) -> None:
        async def run():
            async with Server(
                lambda n, body: event_stream(COMPLETION_EVENTS)
            ) as server:
                upstream = Upstream(server.url)
                upstream.OPENING = 0

                def expired(_ms: float) -> None:
                    raise ConnectionError("lease expired")

                stream = upstream.stream(
                    "/v1/completions", {"prompt": [1]}, sent=expired
                )
                try:
                    with self.assertRaises(ConnectionError):
                        await anext(stream)
                finally:
                    await stream.aclose()
                    await upstream.aclose()
                await asyncio.sleep(0.01)
                return list(server.requests)

        self.assertEqual(asyncio.run(run()), [])


if __name__ == "__main__":
    unittest.main()
