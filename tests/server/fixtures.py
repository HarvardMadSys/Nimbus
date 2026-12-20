"""What the suites share: the library's small profile, mock transports that serve
JSON and server-sent events, and a service wired to a mock engine, whose chat
endpoint streams what its completions endpoint does, as chat chunks."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx

from llm_nimbus.server.engines import Sglang
from llm_nimbus.server.service import Service
from llm_nimbus.server.telemetry import Telemetry
from llm_nimbus.server.upstream import Upstream
from tests.fixtures import PROFILE

ENGINE_INFO = {
    "stream_interval": 1,
    "max_prefill_tokens": 8_192,
    "max_total_num_tokens": 10_000,
}
COMPLETION_EVENTS = [
    {"choices": [{"index": 0, "text": "Hel", "finish_reason": None}]},
    {"choices": [{"index": 0, "text": "lo", "finish_reason": None}]},
    {"choices": [{"index": 0, "text": "!", "finish_reason": "length"}]},
    {
        "choices": [],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    },
]
SSE_HEADERS = {"content-type": "text/event-stream"}
COMPLETIONS_PATH = "/v1/completions"
CHAT_PATH = "/v1/chat/completions"


def sse(events: list[dict], done: bool = True) -> bytes:
    body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    return body + (b"data: [DONE]\n\n" if done else b"")


class SlowSSE(httpx.AsyncByteStream):
    """Server-sent events delivered one at a time, with a pause between them."""

    def __init__(self, events: list[dict], pause_s: float = 0.02) -> None:
        self.events = events
        self.pause_s = pause_s

    async def __aiter__(self):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode() + b"\n\n"
            await asyncio.sleep(self.pause_s)
        yield b"data: [DONE]\n\n"


class ChatSSE(httpx.AsyncByteStream):
    """A completions stream as the engine's chat endpoint sends it: each choice's
    text as its delta's content, the first with the reply's role."""

    def __init__(self, stream: httpx.AsyncByteStream) -> None:
        self.stream = stream
        self.opened = False

    def event(self, line: bytes) -> bytes:
        if not line.startswith(b"data: {"):
            return line
        event = json.loads(line[6:])
        if "choices" in event:
            choices = []
            for choice in event["choices"]:
                delta = {"content": choice["text"]}
                if not self.opened:
                    delta = {"role": "assistant", **delta}
                    self.opened = True
                choices.append(
                    {
                        "index": choice["index"],
                        "delta": delta,
                        "finish_reason": choice["finish_reason"],
                    }
                )
            event = {**event, "object": "chat.completion.chunk", "choices": choices}
        return b"data: " + json.dumps(event).encode()

    def convert(self, piece: bytes) -> bytes:
        return b"\n\n".join(self.event(line) for line in piece.split(b"\n\n"))

    async def __aiter__(self):
        async for piece in self.stream:
            yield self.convert(piece)


def as_chat(response: httpx.Response) -> httpx.Response:
    """A completions route's response from the mock engine's chat endpoint."""
    if response.headers.get("content-type") != SSE_HEADERS["content-type"]:
        return response
    try:
        content = response.content
    except httpx.ResponseNotRead:
        stream = ChatSSE(response.stream)
        return httpx.Response(response.status_code, stream=stream, headers=SSE_HEADERS)
    converted = ChatSSE(response.stream).convert(content)
    return httpx.Response(response.status_code, content=converted, headers=SSE_HEADERS)


def mock_client(base_url: str, routes: dict[str, object]) -> httpx.AsyncClient:
    """Routes by path: a function of the request, JSON, a slow stream, or events.
    Without a route of its own, the chat endpoint serves the completions route's
    stream as chat chunks."""

    def serve(request: httpx.Request, route: object) -> httpx.Response:
        if callable(route):
            return route(request)
        if isinstance(route, dict):
            return httpx.Response(200, json=route)
        if isinstance(route, SlowSSE):
            return httpx.Response(200, stream=route, headers=SSE_HEADERS)
        return httpx.Response(200, content=route, headers=SSE_HEADERS)

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in routes:
            return serve(request, routes[path])
        if path == CHAT_PATH and COMPLETIONS_PATH in routes:
            return as_chat(serve(request, routes[COMPLETIONS_PATH]))
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=base_url)


class StubTokenizer:
    """Every chat prompt is seven tokens."""

    def chat_ids(self, messages, kwargs=None, tools=None):
        return list(range(7))

    def text_ids(self, text):
        return list(range(len(text)))


def service_for(policy: str = "eager", slow: bool = False) -> Service:
    completions = SlowSSE(COMPLETION_EVENTS) if slow else sse(COMPLETION_EVENTS)
    local = Upstream(
        "http://engine",
        http=mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": completions,
                "/abort_request": {},
            },
        ),
    )
    return Service(
        PROFILE,
        Sglang(local),
        StubTokenizer(),
        Telemetry(None, keep=True),
        policy=policy,
        model="test-model",
        poll_interval_s=0.0,
    )


def declining_service() -> Service:
    """Even an idle engine would miss the first-token deadline."""
    service = service_for("certified_commit")
    service.profile = replace(
        PROFILE, step=replace(PROFILE.step, prefill_batch_overhead_ms=600.0)
    )
    return service
