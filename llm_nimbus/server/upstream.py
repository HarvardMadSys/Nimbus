"""The upstream the router reaches its engine through.

An upstream streams an OpenAI-compatible completion, relays its chunks with a
timestamp, aborts by closing the stream, and reads usage, including cached prompt
tokens where reported.

It streams over keep-alive HTTP/1.1 connections of its own, read with h11, so a
request goes onto an idle connection in the step that starts its stream, before
the event loop runs another callback, and a chunk is stamped when its bytes
arrive. Through httpx, a request reached its socket twelve loop iterations after
its stream started, each behind every callback then queued, the router's decisions
among them. It keeps as many connections idle as the server expects streams to
need soon, opened in the background a few at a time, since a burst of streams that
opens its own connections holds up the loop. httpx serves the engine's other
calls, but aborts, which a burst of cutoffs sends many of at once, and streams
when the upstream is given a client, as tests give one.
"""

from __future__ import annotations

import asyncio
import contextlib
import ssl
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any

import h11
import httpx
import orjson


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Chunk:
    """One server-sent event from a stream: the text it carries, the finish reason
    and usage when present, when it arrived, the raw line to relay, whether it has
    a choice, as every chunk with output does, the running output count when it
    carries one, the thinking of a reasoning model that a chat endpoint splits from
    the text, whether it carries a piece of a tool call, and whether a chat chunk
    carries any output at all, which the one that only opens the reply with its
    role does not; tokens_in counts its tokens."""

    text: str
    finish_reason: str | None
    usage: Usage | None
    arrived_ms: float
    raw: bytes
    has_choice: bool = True
    # The tokens generated so far: the usage's completion tokens, or the count in
    # the per-token timings llama-server streams with timings_per_token.
    generated: int | None = None
    reasoning: str = ""
    calls: bool = False
    output: bool = True

    def tokens(self, counted: int) -> int:
        """The tokens it carries, given those counted before it."""
        return tokens_in(self, counted)


def parse_usage(usage: Mapping[str, Any] | None) -> Usage | None:
    if not usage:
        return None
    details = usage.get("prompt_tokens_details") or {}
    return Usage(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        cached_tokens=int(details.get("cached_tokens") or 0),
    )


class StreamError(RuntimeError):
    """An error event in a stream whose response began as a success, with the code
    the event gives, when it gives one."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class UpstreamError(RuntimeError):
    """A response that failed: an error status, with its body, whose start the
    message gives, or a connection that ended before the response did, which has
    no status and no body."""

    def __init__(
        self, message: str, status: int | None = None, body: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


def parse_event(data: bytes, arrived_ms: float) -> Chunk:
    """Read a completions or chat-completions stream event into a chunk; an error
    event raises, so the stream fails as a failed response does."""
    payload = orjson.loads(data)
    if "error" in payload:
        error = payload["error"]
        message = error.get("message") if isinstance(error, dict) else error
        code = error.get("code") if isinstance(error, dict) else None
        raise StreamError(
            str(message or "error event in the stream"),
            code=code if isinstance(code, int) else None,
        )
    text = reasoning = ""
    calls = False
    finish = None
    chat = False
    for choice in payload.get("choices") or ():
        delta = choice.get("delta")
        if delta:
            chat = True
            text += delta.get("content") or ""
            # Providers name a reasoning model's thinking either way.
            thinking = delta.get("reasoning_content") or delta.get("reasoning")
            reasoning += thinking if isinstance(thinking, str) else ""
            calls = calls or bool(delta.get("tool_calls"))
        else:
            text += choice.get("text") or ""
        finish = choice.get("finish_reason") or finish
    usage = parse_usage(payload.get("usage"))
    timings = payload.get("timings") or {}
    generated = usage.completion_tokens if usage else timings.get("predicted_n")
    return Chunk(
        text,
        finish,
        usage,
        arrived_ms,
        data,
        has_choice=bool(payload.get("choices")),
        generated=None if generated is None else int(generated),
        reasoning=reasoning,
        calls=calls,
        output=not chat or bool(text or reasoning or calls),
    )


async def sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """A server-sent event stream's lines, split at line feeds alone: httpx's lines
    also break at characters such as U+2028, which JSON text may carry raw."""
    buffer = b""
    async for data in response.aiter_bytes():
        *lines, buffer = (buffer + data).split(b"\n")
        for line in lines:
            yield line.rstrip(b"\r").decode()
    if buffer:
        yield buffer.rstrip(b"\r").decode()


def tokens_in(chunk: Chunk, counted: int) -> int:
    """The tokens a chunk carries, given those counted before it: the growth of the
    running output count where the engine streams one, which counts the tokens of a
    chunk it merged or of tokens it sent no chunk for, as a chat reply's closing
    token, which only the usage after its last choice counts; otherwise one per
    chunk with a choice, unless the chunk only closes the stream with a finish
    reason, or is a chat chunk with no output, as the one that opens a reply with
    its role is."""
    if chunk.generated is not None:
        return max(0, chunk.generated - counted)
    if not chunk.has_choice or not chunk.output:
        return 0
    return 0 if chunk.finish_reason and not chunk.text else 1


class Connection(asyncio.Protocol):
    """One keep-alive HTTP/1.1 connection, with h11's state of it: each piece that
    arrives is queued, stamped with when it came, for the stream reading the
    response, and so is the connection's end, once, as an empty piece."""

    def __init__(self, now_ms: Callable[[], float]) -> None:
        self.now_ms = now_ms
        self.h11 = h11.Connection(h11.CLIENT)
        self.transport: asyncio.Transport | None = None
        self.received: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue()
        self.bytes_received = 0
        # When the bytes h11 read last came.
        self.arrived_ms = 0.0
        self.ended = False
        # Told of the end while the connection waits idle in a pool.
        self.on_end: Callable[[Connection], None] | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def data_received(self, data: bytes) -> None:
        self.bytes_received += len(data)
        self.received.put_nowait((data, self.now_ms()))

    def eof_received(self) -> None:
        self.end()

    def connection_lost(self, exc: Exception | None) -> None:
        self.end()

    def end(self) -> None:
        if not self.ended:
            self.ended = True
            self.received.put_nowait((b"", self.now_ms()))
            if self.on_end is not None:
                self.on_end(self)

    def idle(self) -> bool:
        """Whether a request can go out on it now: open, between responses, and
        holding nothing unread."""
        return (
            not self.ended
            and not self.transport.is_closing()
            and self.h11.our_state is h11.IDLE
            and self.h11.their_state is h11.IDLE
            and self.received.empty()
            and not self.h11.trailing_data[0]
        )

    def close(self) -> None:
        self.transport.close()
        self.end()

    async def next_event(self) -> tuple[Any, float]:
        """The response's next h11 event, and when the bytes that completed it
        came; the connection's end mid-response raises h11.RemoteProtocolError."""
        while True:
            event = self.h11.next_event()
            if event is not h11.NEED_DATA:
                return event, self.arrived_ms
            data, self.arrived_ms = await self.received.get()
            self.h11.receive_data(data)


class Upstream:
    """An OpenAI-compatible streaming endpoint."""

    # How long a response that sent [DONE] has to end before its connection is
    # closed rather than kept.
    END_TIMEOUT_S = 1.0
    # Connections opened at once to keep the pool ready: enough to fill it long
    # before requests that arrived together reach their cutoff, few enough that
    # opening them never holds up the loop.
    OPENING = 4
    # The most idle connections kept ready, however many are wanted.
    MOST_READY = 256
    # How long the pool waits after a connection failed to open before it opens
    # more; a stream that needs one meanwhile connects itself.
    RETRY_S = 1.0

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        http: httpx.AsyncClient | None = None,
        clock=time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers or {})
        self.clock = clock
        # A given client streams too; otherwise streams use connections of their
        # own, and the client serves the other calls.
        self.streams_by_http = http is not None
        # The other calls go to the engine's endpoints besides completions, aborts
        # among them, and a burst of cutoffs or a shutdown sends many aborts at once,
        # so the pool is uncapped rather than queue them behind httpx's default of 100.
        self.http = http or httpx.AsyncClient(
            base_url=self.base_url,
            headers=self.headers,
            timeout=httpx.Timeout(None),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
        )
        url = urllib.parse.urlsplit(self.base_url)
        self.host = url.hostname or "localhost"
        self.port = url.port or (443 if url.scheme == "https" else 80)
        self.authority = url.netloc.rpartition("@")[2]
        self.base_path = url.path.rstrip("/")
        self.ssl = ssl.create_default_context() if url.scheme == "https" else None
        # Idle connections, the most recently used last; connections whose
        # responses sent [DONE] but have yet to end; connections being opened for
        # the pool; how many idle ones streams may soon need (keep_ready); and the
        # loop's time before which a failure to connect stops the pool opening any.
        self.idle: list[Connection] = []
        self.ending: set[asyncio.Task] = set()
        self.opening: set[asyncio.Task] = set()
        self.wanted = 0
        self.retry_at = 0.0
        self.closed = False

    def now_ms(self) -> float:
        return self.clock() * 1_000

    def keep_ready(self, count: int) -> None:
        """Keep count connections idle, at most MOST_READY, for streams that may
        start soon, opening those missing in the background, OPENING at a time, so
        that a burst of streams finds its connections open instead of opening them
        on its way out; one the server closes while idle is opened again, and each
        stream that starts counts against count until the next call. A given
        client keeps connections of its own, so with one it does nothing."""
        self.wanted = min(count, self.MOST_READY)
        self._fill()

    def stream(
        self,
        path: str,
        body: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
        sent: Callable[[float], None] | None = None,
    ) -> AsyncIterator[Chunk]:
        """POST a streaming request and yield its events until [DONE]. The request
        is written in the stream's first step, when a connection is idle, and sent
        gets the time it was written, or, with a given client, handed to it.
        Closing the iterator closes the connection, which the engine treats as an
        abort."""
        request_body = {**body, "stream": True}
        request_body.setdefault("stream_options", {"include_usage": True})
        if self.streams_by_http:
            return self._stream_by_http(path, request_body, headers or {}, sent)
        return self._stream(path, request_body, headers or {}, sent)

    async def post(self, path: str, body: Mapping[str, Any]) -> None:
        """POST a request that is not a stream, on a connection of the pool as a
        stream's goes, or through a given client, and read its whole reply; an
        error status, or a connection that ends first, raises UpstreamError."""
        if self.streams_by_http:
            response = await self.http.post(path, json=dict(body))
            if response.status_code >= 400:
                raise UpstreamError(
                    f"{response.status_code} from {self.base_url}{path}: "
                    f"{response.text[:500]}",
                    status=response.status_code,
                    body=response.text,
                )
            return
        payload = orjson.dumps(body)
        connection, response = await self._send(
            self._request(path, payload, {}, "application/json"), payload, None
        )
        ended = False
        try:
            text = await self._read_to_end(connection)
            ended = True
        except h11.RemoteProtocolError as error:
            raise UpstreamError(
                f"the connection to {self.base_url} ended mid-response: {error}"
            ) from error
        finally:
            if ended:
                self._keep(connection)
            else:
                connection.close()
        if response.status_code >= 400:
            raise UpstreamError(
                f"{response.status_code} {response.reason.decode()} from "
                f"{self.base_url}{path}: {text[:500]}",
                status=response.status_code,
                body=text,
            )

    def _request(
        self, path: str, payload: bytes, headers: Mapping[str, str], accept: str
    ) -> h11.Request:
        return h11.Request(
            method="POST",
            target=self.base_path + path,
            headers=[
                ("Host", self.authority),
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(payload))),
                ("Accept", accept),
                ("Accept-Encoding", "identity"),
                *self.headers.items(),
                *headers.items(),
            ],
        )

    async def _stream_by_http(
        self,
        path: str,
        request_body: dict[str, Any],
        headers: Mapping[str, str],
        sent: Callable[[float], None] | None,
    ) -> AsyncIterator[Chunk]:
        if sent is not None:
            sent(self.now_ms())
        async with self.http.stream(
            "POST", path, json=request_body, headers=dict(headers)
        ) as response:
            # The client has serialized this private copy. Its context can
            # hold the json argument until the last event.
            request_body.clear()
            if response.status_code >= 400:
                text = (await response.aread()).decode(errors="replace")
                raise UpstreamError(
                    f"{response.status_code} {response.reason_phrase} from "
                    f"{self.base_url}{path}: {text[:500]}",
                    status=response.status_code,
                    body=text,
                )
            async for line in sse_lines(response):
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                yield parse_event(data.encode(), self.now_ms())

    async def _stream(
        self,
        path: str,
        request_body: dict[str, Any],
        headers: Mapping[str, str],
        sent: Callable[[float], None] | None,
    ) -> AsyncIterator[Chunk]:
        payload = orjson.dumps(request_body)
        del request_body  # Release the prompt ids before waiting for the stream.
        request = self._request(path, payload, headers, "text/event-stream")
        connection, response = await self._send(request, payload, sent)
        del payload
        # Whether the response ended, so the connection can carry another.
        ended = False
        try:
            if response.status_code >= 400:
                text = await self._read_to_end(connection)
                ended = True
                raise UpstreamError(
                    f"{response.status_code} {response.reason.decode()} from "
                    f"{self.base_url}{path}: {text[:500]}",
                    status=response.status_code,
                    body=text,
                )
            buffer = b""
            while True:
                event, arrived_ms = await connection.next_event()
                if isinstance(event, h11.Data):
                    *lines, buffer = (buffer + bytes(event.data)).split(b"\n")
                elif isinstance(event, h11.EndOfMessage):
                    lines, buffer, ended = [buffer], b"", True
                else:
                    continue
                for line in lines:
                    line = line.rstrip(b"\r")
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        ended = self._end_after_done(connection)
                        return
                    yield parse_event(data, arrived_ms)
                if ended:
                    return
        except h11.RemoteProtocolError as error:
            raise UpstreamError(
                f"the connection to {self.base_url} ended mid-response: {error}"
            ) from error
        finally:
            if ended is True:
                self._keep(connection)
            elif ended is False:
                connection.close()

    async def _send(
        self,
        request: h11.Request,
        payload: bytes,
        sent: Callable[[float], None] | None,
    ) -> tuple[Connection, h11.Response]:
        """Write the request, on an idle connection when one is open, and read the
        response's head. An idle connection the server closed as the request went
        out, ending before any reply, is closed and the request sent again, on the
        next idle connection or a new one; a new one that ends so is an error."""
        connection = self._take()
        while True:
            reused = connection is not None
            if connection is None:
                connection = await self._connect()
            before = connection.bytes_received
            protocol = connection.h11
            try:
                if sent is not None:
                    sent(self.now_ms())
                connection.transport.write(
                    protocol.send(request)
                    + protocol.send(h11.Data(data=payload))
                    + protocol.send(h11.EndOfMessage())
                )
                while True:
                    event, _ = await connection.next_event()
                    if isinstance(event, h11.Response):
                        return connection, event
            except h11.RemoteProtocolError as error:
                connection.close()
                if reused and connection.bytes_received == before:
                    connection = self._take()
                    continue
                raise UpstreamError(
                    f"the connection to {self.base_url} ended before a response: "
                    f"{error}"
                ) from error
            except BaseException:
                connection.close()
                raise

    async def _read_to_end(self, connection: Connection) -> str:
        """The rest of a response's body, as text."""
        body = b""
        while True:
            event, _ = await connection.next_event()
            if isinstance(event, h11.Data):
                body += bytes(event.data)
            elif isinstance(event, h11.EndOfMessage):
                return body.decode(errors="replace")

    def _end_after_done(self, connection: Connection) -> bool | None:
        """After [DONE]: True if the response has ended, as what has been read
        shows, and False if its connection broke; otherwise None, and a task waits
        for the end (_await_end)."""
        protocol = connection.h11
        while protocol.their_state is not h11.DONE:
            try:
                event = protocol.next_event()
            except h11.RemoteProtocolError:
                return False
            if event is h11.NEED_DATA:
                break
        else:
            return True

        def finished(task: asyncio.Task) -> None:
            self.ending.discard(task)
            # Shutdown can cancel the task before _await_end even starts.
            if task.cancelled() and not connection.ended:
                connection.close()

        task = asyncio.get_running_loop().create_task(self._await_end(connection))
        self.ending.add(task)
        task.add_done_callback(finished)
        return None

    async def _await_end(self, connection: Connection) -> None:
        """Keep the connection once its response ends, or close it if the end does
        not come within END_TIMEOUT_S."""
        try:
            async with asyncio.timeout(self.END_TIMEOUT_S):
                while True:
                    event, _ = await connection.next_event()
                    if isinstance(event, h11.EndOfMessage):
                        break
        except (TimeoutError, h11.RemoteProtocolError):
            connection.close()
            return
        except BaseException:
            connection.close()
            raise
        self._keep(connection)

    async def _connect(self) -> Connection:
        _, connection = await asyncio.get_running_loop().create_connection(
            lambda: Connection(self.now_ms),
            self.host,
            self.port,
            ssl=self.ssl,
            server_hostname=self.host if self.ssl else None,
        )
        return connection

    def _take(self) -> Connection | None:
        """The idle connection used last, closing any found unusable before it. A
        stream that finds the pool empty or leaves it so has a spare opened in the
        background, so the next stream need not connect on its way out, and the
        pool is filled again to what is wanted (keep_ready)."""
        connection = None
        while self.idle:
            candidate = self.idle.pop()
            candidate.on_end = None
            if candidate.idle():
                connection = candidate
                break
            candidate.close()
        # The stream is one of those the pool was kept ready for, so a burst does
        # not have the pool open their connections again as it takes them.
        self.wanted = max(0, self.wanted - 1)
        self._fill(at_least=1)
        return connection

    def _fill(self, at_least: int = 0) -> None:
        """Open connections in the background until those idle and those being
        opened number what is wanted, or at_least, OPENING at a time; none for
        RETRY_S after one failed to open."""
        if self.closed or self.streams_by_http:
            return
        loop = asyncio.get_running_loop()
        if loop.time() < self.retry_at:
            return
        wanted = max(self.wanted, at_least)
        while (
            len(self.opening) < self.OPENING
            and len(self.idle) + len(self.opening) < wanted
        ):
            self.opening.add(loop.create_task(self._open()))

    async def _open(self) -> None:
        """Open a connection for the pool, then more while it wants them."""
        task = asyncio.current_task()
        try:
            connection = await self._connect()
        except OSError:
            # A stream that connects meets the failure itself.
            self.retry_at = asyncio.get_running_loop().time() + self.RETRY_S
            return
        finally:
            self.opening.discard(task)
        self._pool(connection)
        self._fill()

    def _pool(self, connection: Connection) -> None:
        """Make an idle connection the next a stream takes. One that ends while
        idle, as when the server closes a connection it kept idle long enough,
        leaves the pool, and another is opened if the pool wants it."""
        if self.closed:
            connection.close()
            return
        connection.on_end = self._dropped
        self.idle.append(connection)

    def _dropped(self, connection: Connection) -> None:
        connection.on_end = None
        with contextlib.suppress(ValueError):
            self.idle.remove(connection)
        self._fill()

    def _keep(self, connection: Connection) -> None:
        """Pool a connection whose response ended, if both sides allow another."""
        protocol = connection.h11
        if protocol.our_state is h11.DONE and protocol.their_state is h11.DONE:
            protocol.start_next_cycle()
            if connection.idle():
                self._pool(connection)
                return
        connection.close()

    async def aclose(self) -> None:
        self.closed = True
        pending = (*self.ending, *self.opening)
        for task in pending:
            task.cancel()
        for connection in self.idle:
            connection.on_end = None
            connection.close()
        self.idle.clear()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            self.opening.clear()
        await self.http.aclose()
