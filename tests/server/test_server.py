"""The ASGI app and the asyncio layer end to end, against a mock engine transport
and a fake llama-server: a chat request sent to the engine's chat endpoint with the
ids the router rendered, its reply relayed as the engine split it into reasoning,
answer, and tool calls, the template's variables and refusals, the
requests the router refuses, those past the model's context included, and those
past only the engine's, which it declines, telemetry, load snapshots that stay
apart from the router's count, the connections the engine's pool keeps ready, a
session's turns in one slot, resuming from checkpoints as the engine does, flushes
and engines that cannot flush, refusing an engine that breaks the contract, an
engine that fails, a client that leaves, the aborts the engine is sent when the
router ends a local stream early, a stream started inside its dispatch, and the
requests the router declines back to its caller, with what the caller's headers
tell it, the local admission headers, the router's state and its listeners."""

from __future__ import annotations

import asyncio
import json
import math
import multiprocessing
import os
import signal
import socket
import sys
import tempfile
import time
import unittest
import weakref
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import replace
from http.client import HTTPResponse
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from jinja2 import TemplateError

from llm_nimbus.engines.sglang import PromptIds, prefix_hashes
from llm_nimbus.router import Arrival, RequestState, Router
from llm_nimbus.server.__main__ import main, parse_args
from llm_nimbus.server.engines import Engine, LlamaCpp, Sglang
from llm_nimbus.server.service import SIM_FIELD, Service, create_app, start_task
from llm_nimbus.server.sockets import bind_unix_socket
from llm_nimbus.server.telemetry import Telemetry
from llm_nimbus.server.tokenizer import Tokenizer
from llm_nimbus.server.upstream import Chunk, Upstream
from tests.server.fixtures import (
    COMPLETION_EVENTS,
    ENGINE_INFO,
    PROFILE,
    SSE_HEADERS,
    SlowSSE,
    StubTokenizer,
    declining_service,
    mock_client,
    service_for,
    sse,
)
from tests.server.llama_server import N_BATCH, FakeLlamaServer


class SlowTokenizer(StubTokenizer):
    """A template and tokenizer that take 50 ms, as a long prompt's do."""

    def chat_ids(self, messages, kwargs=None, tools=None):
        time.sleep(0.05)
        return super().chat_ids(messages)


class ThinkingTokenizer(StubTokenizer):
    """Keeps the template variables each chat prompt renders with."""

    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def chat_ids(self, messages, kwargs=None, tools=None):
        self.kwargs.append(dict(kwargs or {}))
        return super().chat_ids(messages)


class RefusingTokenizer(StubTokenizer):
    def chat_ids(self, messages, kwargs=None, tools=None):
        raise TemplateError("tags in the content field")


def capture(seen: list[dict], events: list[dict]):
    """A route that records each request body and streams the events."""

    def route(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=sse(events), headers=SSE_HEADERS)

    return route


def service_with(info: dict, seen: list[dict] | None = None) -> Service:
    """An eager service whose engine reports info as its configuration, recording
    in seen, when given, each request body the engine gets."""
    service = service_for()
    service.local.http = mock_client(
        "http://engine",
        {
            "/server_info": info,
            "/v1/completions": (
                sse(COMPLETION_EVENTS)
                if seen is None
                else capture(seen, COMPLETION_EVENTS)
            ),
            "/abort_request": {},
        },
    )
    return service


async def chat(service: Service, messages, **fields) -> list[dict]:
    app = create_app(service)
    await service.start()
    chunks = []
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router"
        ) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": messages,
                "stream": True,
                "max_tokens": 3,
                **fields,
            },
            headers={"X-Session-Id": "s1"},
        ) as response,
    ):
        assert response.status_code == 200, response.status_code
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                data = line[5:].strip()
                chunks.append(None if data == "[DONE]" else json.loads(data))
    await asyncio.sleep(0.01)  # let the boundary flush run
    await service.stop()
    return chunks


class ChatThroughTheRouter(unittest.TestCase):
    def test_local_route_relays_in_chat_format_and_records(self) -> None:
        service = service_for()
        chunks = asyncio.run(chat(service, [{"role": "user", "content": "hi"}]))
        self.assertIsNone(chunks[-1])
        texts = [
            c["choices"][0]["delta"].get("content", "")
            for c in chunks[:-1]
            if c["choices"]
        ]
        self.assertEqual("".join(texts), "Hello!")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(chunks[0]["object"], "chat.completion.chunk")
        usage_chunks = [c for c in chunks[:-1] if c.get("usage")]
        self.assertEqual(usage_chunks[-1]["usage"]["completion_tokens"], 3)
        record = service.telemetry.records[0]
        self.assertEqual(
            (record.route, record.decision, record.prompt_tokens, record.output_tokens),
            ("local", "admitted", 7, 3),
        )
        self.assertEqual(len(record.token_ms), 3)
        self.assertFalse(record.ttft_miss)
        # Decided, written to the engine, then answered.
        self.assertLessEqual(record.dispatch_ms, record.sent_ms)
        self.assertLessEqual(record.sent_ms, record.first_token_ms)
        # A recorded request leaves the router's state.
        self.assertEqual(service.driver.requests, {})

    def test_the_ttft_clock_starts_when_the_request_arrives(self) -> None:
        """The client waits through the template and the tokenizer, so a request's
        deadline counts from its receipt, not from its encoded prompt."""
        service = service_for()
        service.tokenizer = SlowTokenizer()
        asyncio.run(chat(service, [{"role": "user", "content": "hi"}]))
        record = service.telemetry.records[0]
        self.assertGreaterEqual(record.first_token_ms - record.arrival_ms, 50.0)

    def test_admission_counts_the_time_the_tokenizer_took(self) -> None:
        """A 470 ms prefill meets a 500 ms deadline from receipt, but not after 50
        ms of tokenizing, while the 300 ms remote route still does: the request
        is declined as it arrives."""
        service = service_for("certified_commit")
        service.tokenizer = SlowTokenizer()
        service.profile = replace(
            PROFILE, step=replace(PROFILE.step, prefill_batch_overhead_ms=470.0)
        )
        response = asyncio.run(post(service, "/v1/chat/completions", BODY))
        self.assertEqual(response.status_code, 409)
        record = service.telemetry.records[0]
        self.assertEqual(
            (record.route, record.decision), ("remote", "declined_at_arrival")
        )

    def test_a_cutoff_after_a_relayed_first_token_keeps_the_local_response(
        self,
    ) -> None:
        """The router learns of a first token when its window closes, after the
        client has it; a cutoff in between must not start a second response."""
        service = service_for("lazy")
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": SlowSSE(COMPLETION_EVENTS, pause_s=0.1),
            },
        )
        # The cutoff falls 50 ms after arrival, inside a 200 ms window.
        service.profile = replace(
            PROFILE, provider=replace(PROFILE.provider, ttft_fixed_ms=450.0)
        )
        service.step_window_ms = 200.0
        chunks = asyncio.run(chat(service, [{"role": "user", "content": "hi"}]))
        texts = [
            c["choices"][0]["delta"].get("content", "")
            for c in chunks[:-1]
            if c.get("choices")
        ]
        self.assertEqual("".join(texts), "Hello!")

    def test_startup_refuses_an_engine_that_breaks_the_contract(self) -> None:
        service = service_for()
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": dict(ENGINE_INFO, stream_interval=4)},
        )

        async def run():
            with self.assertRaises(RuntimeError):
                await service.start()

        asyncio.run(run())


def llama_service(policy: str, **options) -> tuple[Service, FakeLlamaServer]:
    """The router in front of a fake llama-server."""
    server = FakeLlamaServer(PROFILE.step, **options)
    service = Service(
        PROFILE,
        LlamaCpp(server.upstream()),
        StubTokenizer(),
        Telemetry(None, keep=True),
        policy=policy,
        model="test-model",
        poll_interval_s=0.0,
    )
    return service, server


async def complete(client: httpx.AsyncClient, prompt: list[int]) -> None:
    """Send a prompt of token ids as a completion and read it to its end."""
    body = {"prompt": prompt, "max_tokens": 3, "stream": True}
    async with client.stream("POST", "/v1/completions", json=body) as response:
        assert response.status_code == 200, response.status_code
        async for _ in response.aiter_lines():
            pass
    await asyncio.sleep(0.01)  # let the boundary flush run


async def complete_in_turn(service: Service, prompts: list[list[int]]) -> None:
    """Start the router, send each prompt of token ids as a completion after the
    one before it ends, then stop."""
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        for prompt in prompts:
            await complete(client, prompt)
    await service.stop()


async def flush_between(
    service: Service, before: list[int], after: list[int]
) -> httpx.Response:
    """Start the router, complete one prompt, flush, complete another, then stop;
    the flush's response."""
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        await complete(client, before)
        flushed = await client.post("/router/flush")
        await complete(client, after)
    await service.stop()
    return flushed


class LlamaCppThroughTheRouter(unittest.TestCase):
    def test_a_session_returns_to_its_slot_and_reuses_its_prompt(self) -> None:
        """Each local request runs in the slot the router picks, which keeps the
        prompt for the session's next turn: the router's estimate is the engine's
        count, and every token is counted from the running count it streams."""
        service, server = llama_service("eager")
        first = list(range(100, 140))
        asyncio.run(complete_in_turn(service, [first, first + list(range(500, 520))]))
        # The startup probe used slots 0 and 1; the turns both ran in slot 0.
        self.assertEqual(server.sent_slots[-2:], [0, 0])
        records = service.telemetry.records
        self.assertEqual([r.route for r in records], ["local", "local"])
        self.assertEqual(
            [(r.cached_tokens_estimated, r.cached_tokens_reported) for r in records],
            [(0, 0), (40, 40)],
        )
        self.assertEqual(
            [(r.output_tokens, len(r.token_ms)) for r in records], [(3, 3)] * 2
        )
        self.assertEqual(
            (service.profile.chunk_size_tokens, service.profile.max_running_requests),
            (N_BATCH, 8),
        )

    def test_a_flush_leaves_a_sessions_next_turn_nothing_to_reuse(self) -> None:
        """Flushing overwrites every slot's prompt, so the turn that would have
        reused its session's prompt computes it whole, as the router plans."""
        service, server = llama_service("eager")
        first = list(range(100, 140))
        flushed = asyncio.run(
            flush_between(service, first, first + list(range(500, 520)))
        )
        self.assertEqual(
            (flushed.status_code, flushed.json()), (200, {"flushed": True})
        )
        # The flush sent one short prompt to each of the eight slots, in order,
        # before the second turn.
        self.assertEqual(server.sent_slots[-9:-1], list(range(8)))
        records = service.telemetry.records
        self.assertEqual(
            [(r.cached_tokens_estimated, r.cached_tokens_reported) for r in records],
            [(0, 0), (0, 0)],
        )

    def test_with_checkpoints_the_estimate_is_the_engines_count(self) -> None:
        """On a sliding-window model a prompt that leaves the slot's prompt resumes
        from a checkpoint, a token short of it: the second turn from the first
        prompt's last one, and a branch back from the newest within the first
        prompt, which the second turn saved where it resumed."""
        service, server = llama_service("eager", splits=(68, 4))
        first = list(range(100, 300))
        second = first[:-1] + list(range(500, 540))
        branch = first[:-1] + list(range(700, 720))
        asyncio.run(complete_in_turn(service, [first, second, branch]))
        self.assertEqual(server.sent_slots[-3:], [0, 0, 0])
        records = service.telemetry.records
        self.assertEqual(
            [(r.cached_tokens_estimated, r.cached_tokens_reported) for r in records],
            [(0, 0), (195, 195), (194, 194)],
        )

    def test_a_long_session_keeps_the_checkpoints_the_engine_keeps(self) -> None:
        """Once a slot holds all but one of its checkpoints, the engine thins those
        of earlier requests to the minimum step before dropping the oldest, so a
        branch back into a long session resumes from the newest one it kept, at
        235 rather than the dropped 312, and the router's estimate follows."""
        service, server = llama_service(
            "eager", splits=(68, 4), max_checkpoints=6, min_step=100
        )
        service.engine.CHECKPOINTS, service.engine.CHECKPOINT_MIN_STEP = 6, 100
        prompts = [list(range(100, 300))]
        for k in range(1, 6):
            prompts.append(prompts[-1][:-1] + list(range(1_000 * k, 1_000 * k + 40)))
        branch = prompts[-1][:312] + list(range(9_000, 9_020))
        asyncio.run(complete_in_turn(service, [*prompts, branch]))
        self.assertEqual(server.checkpoints[0][:2], [132, 235])
        records = service.telemetry.records
        self.assertEqual(
            [r.cached_tokens_estimated for r in records],
            [r.cached_tokens_reported for r in records],
        )
        self.assertEqual(records[-1].cached_tokens_reported, 234)

    def test_eager_and_lazy_accept_llama_cpp_mixed_batches(self) -> None:
        async def start(policy: str) -> None:
            service, _ = llama_service(policy)
            try:
                await service.start()
            finally:
                await service.stop()

        for policy in ("lazy", "eager"):
            with self.subTest(policy=policy):
                asyncio.run(start(policy))


async def post_flush(service: Service) -> httpx.Response:
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        response = await client.post("/router/flush")
    await service.stop()
    return response


class RouterFlush(unittest.TestCase):
    def test_an_engine_that_refuses_leaves_the_flush_undone(self) -> None:
        # The mock SGLang engine has no /flush_cache, so it refuses.
        response = asyncio.run(post_flush(service_for("certified_commit")))
        self.assertEqual(response.status_code, 502)
        self.assertFalse(response.json()["flushed"])
        self.assertIn("refused", response.json()["reason"])

    def test_an_engine_without_a_cache_cannot_flush(self) -> None:
        local = Upstream("http://engine", http=mock_client("http://engine", {}))
        service = Service(
            PROFILE,
            Engine(local),
            StubTokenizer(),
            Telemetry(None, keep=True),
            policy="certified_commit",
            model="test-model",
            poll_interval_s=0.0,
        )
        response = asyncio.run(post_flush(service))
        self.assertEqual(response.status_code, 501)
        self.assertIn("cannot flush", response.json()["reason"])


class TelemetryFile(unittest.TestCase):
    def test_records_land_in_the_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "telemetry.jsonl"
            service = service_for()
            service.telemetry = Telemetry(path)
            asyncio.run(chat(service, [{"role": "user", "content": "hi"}]))
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["route"], "local")
            self.assertEqual(service.telemetry.records, [])


class LoadSnapshots(unittest.TestCase):
    def test_only_a_disagreement_that_persists_is_logged(self) -> None:
        service = service_for("certified_commit")
        polls = Service.LOAD_POLLS
        with self.assertLogs("nimbus", level="INFO") as logs:
            # Polls apart for a while, as requests in transit leave them, or apart
            # by less than the tolerance however long, say nothing.
            for _ in range(polls - 1):
                service.check_load(0, 5)
            service.check_load(0, 0)
            for _ in range(2 * polls):
                service.check_load(2, 0)
            # Polls that stay apart warn once, and the end of it is said.
            for _ in range(2 * polls):
                service.check_load(129, 5)
            service.check_load(0, 0)
        self.assertEqual([r.levelname for r in logs.records], ["WARNING", "INFO"])
        self.assertIn(
            "the engine runs 129 and queues 5 requests; the router counts 0",
            logs.records[0].getMessage(),
        )


class ReadyConnections(unittest.TestCase):
    def test_the_pool_is_kept_ready_for_the_requests_the_engine_can_start(
        self,
    ) -> None:
        """The engine's pool holds a connection for each waiting request it has
        room to start."""
        service = service_for("certified_commit")
        service.profile = replace(service.profile, max_running_requests=4)
        statuses = ["waiting"] * 5 + ["dispatched"] * 2 + ["resident", "remote", "done"]
        for i, status in enumerate(statuses):
            service.driver.router.requests[f"r{i}"] = RequestState(
                f"r{i}", None, 0.0, 10, 0, 16, 500.0, 300.0, 400.0, status=status
            )
        wanted: list[int] = []
        service.local.keep_ready = wanted.append
        service.keep_connections()
        # Room for 4 - 1 - 2 = 1 of the five waiting.
        self.assertEqual(wanted, [1])

    def test_the_pool_follows_what_the_router_applied_once_it_is_applied(
        self,
    ) -> None:
        service = service_for("certified_commit")
        counts: list[int] = []
        service.local.keep_ready = counts.append

        async def run() -> tuple[int, int]:
            service.loop = asyncio.get_running_loop()
            service.driver.apply([])
            service.driver.apply([])
            during = len(counts)
            await asyncio.sleep(0)
            return during, len(counts)

        self.assertEqual(asyncio.run(run()), (0, 1))


class ClientDisconnect(unittest.TestCase):
    def test_a_client_that_leaves_frees_its_request_and_the_next_arrival_proceeds(
        self,
    ) -> None:
        """A departed client's request stops being a resident, so the GPU is free for
        the next arrival instead of waiting for a boundary that never comes. The
        response generator is closed as the server closes it on a disconnect."""
        service = service_for("certified_commit", slow=True)
        body = {"messages": [{"role": "user", "content": "hi"}], "stream": True}

        async def run():
            await service.start()
            stream = service.submit("chat", body, list(range(7)), "s1")
            await stream.__anext__()  # the first chunk reaches the client
            await asyncio.sleep(0.03)  # a second token arrives, then the client leaves
            await stream.aclose()
            await asyncio.sleep(0.01)
            self.assertNotIn("r1", service.driver.requests)
            second = [
                chunk
                async for chunk in service.submit("chat", body, list(range(7)), "s2")
            ]
            self.assertEqual(second[-1], b"data: [DONE]\n\n")
            await asyncio.sleep(0.01)
            self.assertNotIn("r2", service.driver.requests)
            await service.stop()

        asyncio.run(run())
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["cancelled", "admitted"]
        )

    def test_a_client_that_leaves_while_its_request_waits_is_recorded(self) -> None:
        """A request that leaves the queue is recorded as cancelled, as one that
        leaves mid-stream is, so telemetry holds one record per request."""
        service = service_for("certified_commit")

        async def run():
            await service.start()
            first = service.submit("chat", BODY, list(range(7)), "s1")
            second = service.submit("chat", BODY, list(range(7)), "s2")
            reads = [asyncio.ensure_future(anext(s)) for s in (first, second)]
            await asyncio.sleep(0)  # both arrive, the second while the first prefills
            self.assertEqual(service.driver.requests["r2"].status, "waiting")
            reads[1].cancel()  # the second client leaves
            await asyncio.gather(reads[1], return_exceptions=True)
            self.assertNotIn("r2", service.driver.requests)
            await reads[0]
            async for _ in first:
                pass
            await asyncio.sleep(0.01)
            await service.stop()

        asyncio.run(run())
        self.assertEqual(
            {r.request_id: r.decision for r in service.telemetry.records},
            {"r1": "admitted", "r2": "cancelled"},
        )


BODY = {"messages": [{"role": "user", "content": "hi"}], "stream": True}


class EngineAborts(unittest.TestCase):
    """A local stream the router ends early, when its client leaves or the router
    stops, is aborted in the engine as well, by the id the request was sent with:
    SGLang notices a closed stream before the first token only seconds later."""

    def setUp(self) -> None:
        self.sent: list[dict] = []
        self.aborted: list[dict] = []

    def engine(self, stream: SlowSSE) -> httpx.AsyncClient:
        """An engine that records each request it is sent and each abort."""

        def completions(request: httpx.Request) -> httpx.Response:
            self.sent.append(json.loads(request.content))
            return httpx.Response(200, stream=stream, headers=SSE_HEADERS)

        def abort(request: httpx.Request) -> httpx.Response:
            self.aborted.append(json.loads(request.content))
            return httpx.Response(200)

        return mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": completions,
                "/abort_request": abort,
            },
        )

    def test_a_request_whose_client_leaves_is_aborted_in_the_engine(self) -> None:
        service = service_for("certified_commit")
        service.local.http = self.engine(SlowSSE(COMPLETION_EVENTS))

        async def run():
            await service.start()
            stream = service.submit("chat", BODY, list(range(7)), "s1")
            await stream.__anext__()  # the first chunk reaches the client
            await stream.aclose()
            await service.stop()

        asyncio.run(run())
        self.assertEqual(self.aborted, [{"rid": self.sent[0]["rid"]}])

    def test_stopping_aborts_the_requests_still_streaming(self) -> None:
        """The aborts reach the engine before the router closes its connections."""
        service = service_for("certified_commit")
        service.local.http = self.engine(SlowSSE(COMPLETION_EVENTS))

        async def run():
            await service.start()
            stream = service.submit("chat", BODY, list(range(7)), "s1")
            await stream.__anext__()
            await service.stop()
            await stream.aclose()

        asyncio.run(run())
        self.assertEqual(self.aborted, [{"rid": self.sent[0]["rid"]}])


class EngineFailures(unittest.TestCase):
    def test_even_a_stream_that_ends_in_its_first_frame_keeps_its_headers(self) -> None:
        """An upstream error can settle the request before the endpoint reads
        the error off its queue. A single chunk can finish just as soon."""
        for path, body in (
            ("/v1/chat/completions", BODY),
            ("/v1/completions", {"prompt": list(range(7))}),
        ):
            for failed in (False, True):
                with self.subTest(path=path, failed=failed):
                    service = service_for()
                    service.engine.claim = lambda request_id, ids: 3
                    events = (
                        [{"error": {"message": "no room"}}]
                        if failed
                        else [COMPLETION_EVENTS[2]]
                    )
                    service.local.http = mock_client(
                        "http://engine",
                        {
                            "/server_info": ENGINE_INFO,
                            "/v1/completions": sse(events),
                        },
                    )
                    headers = {"X-Nimbus-Request-Id": "gateway"}
                    with (
                        self.assertLogs("nimbus", level="ERROR")
                        if failed
                        else self.assertNoLogs("nimbus", level="ERROR")
                    ):
                        response = asyncio.run(post(service, path, body, headers))
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.headers["X-Nimbus-Local-Request-Id"], "r1"
                    )
                    self.assertEqual(response.headers["X-Nimbus-Decision"], "admitted")
                    self.assertEqual(
                        response.headers["X-Nimbus-Cached-Tokens-Estimated"], "3"
                    )
                    self.assertIn(b"no room" if failed else b"[DONE]", response.content)
                    (record,) = service.telemetry.records
                    self.assertEqual(record.caller_request_id, "gateway")
                    self.assertEqual(
                        record.decision, "failed" if failed else "admitted"
                    )
                    self.assertFalse(service.driver.requests)

    def test_a_failed_local_stream_frees_the_gpu_for_the_next_request(self) -> None:
        """An engine error ends the request in the Router as well as for its client,
        so the next request is served instead of waiting on a prefill that never
        ends."""
        service = service_for("certified_commit")
        responses = iter(
            [
                httpx.Response(500),
                httpx.Response(
                    200, content=sse(COMPLETION_EVENTS), headers=SSE_HEADERS
                ),
            ]
        )
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": lambda request: next(responses),
            },
        )

        async def run():
            await service.start()
            first = [c async for c in service.submit("chat", BODY, [1] * 7, "s1")]
            second = service.submit("chat", BODY, [1] * 7, "s2")
            second = await asyncio.wait_for(collect(second), timeout=5)
            await asyncio.sleep(0.01)
            await service.stop()
            return first, second

        with self.assertLogs("nimbus", level="ERROR"):
            first, second = asyncio.run(run())
        self.assertIn(b'"error"', first[0])
        self.assertEqual(second[-1], b"data: [DONE]\n\n")
        self.assertEqual(
            [(r.request_id, r.route, r.decision) for r in service.telemetry.records],
            [("r1", "local", "failed"), ("r2", "local", "admitted")],
        )

    def test_an_error_event_inside_a_stream_fails_the_request(self) -> None:
        """An engine that aborts a request mid-stream sends an error event inside a
        successful response: the client gets the error, and the request ends as a
        failure, not as a completion."""
        service = service_for("certified_commit")
        error = {"error": {"message": "out of memory", "code": 503}}
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/completions": sse([error])},
        )

        async def run():
            await service.start()
            chunks = [c async for c in service.submit("chat", BODY, [1] * 7, "s1")]
            await asyncio.sleep(0.01)
            await service.stop()
            return chunks

        with self.assertLogs("nimbus", level="ERROR"):
            chunks = asyncio.run(run())
        self.assertIn(b"out of memory", chunks[0])
        self.assertEqual([r.decision for r in service.telemetry.records], ["failed"])
        self.assertEqual(service.driver.completed, 0)


class RequestFields(unittest.TestCase):
    def collect_one(self, service: Service, body: dict) -> None:
        async def run():
            await service.start()
            await collect(service.submit("chat", body, [1] * 7, "s1"))
            await asyncio.sleep(0.01)
            await service.stop()

        asyncio.run(run())

    def test_the_engine_gets_an_explicit_output_limit(self) -> None:
        """The engine's completions endpoint stops at 16 tokens unless told, so a
        request without a limit gets the context its prompt leaves, on either
        endpoint."""
        seen: list[dict] = []
        service = service_for()
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": capture(seen, COMPLETION_EVENTS),
            },
        )
        self.collect_one(service, BODY)
        self.assertEqual(seen[0]["max_tokens"], PROFILE.context_tokens - 7)
        self.assertTrue(seen[0]["stream_options"]["continuous_usage_stats"])

    def test_a_sim_request_runs_its_length_but_plans_without_it(self) -> None:
        """A sim request's max_tokens is its response's length: the engine gets it
        with ignore_eos, while the router plans the allowance of a request without a
        limit, and the flag stays with the router."""
        seen: list[dict] = []
        service = service_for()
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": capture(seen, COMPLETION_EVENTS),
            },
        )
        allowances: list[int] = []
        handle = Router.handle

        def recording(router: Router, event):
            actions = handle(router, event)
            if isinstance(event, Arrival):
                allowances.append(router.requests[event.request_id].allowance)
            return actions

        with mock.patch.object(Router, "handle", recording):
            self.collect_one(service, {**BODY, "max_tokens": 9, SIM_FIELD: True})
        self.assertEqual((seen[0]["max_tokens"], seen[0]["ignore_eos"]), (9, True))
        self.assertNotIn(SIM_FIELD, seen[0])
        profile = service.profile
        self.assertEqual(
            allowances, [profile.slo.output_allowance(7, profile.context_tokens)]
        )
        self.assertGreater(allowances[0], 9)


TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
}


def chat_chunk(delta: dict, generated: int | None, finish: str | None = None) -> dict:
    """A chunk of the engine's chat stream, with the running usage it was asked
    for unless generated is None."""
    chunk = {
        "id": "chatcmpl-engine",
        "object": "chat.completion.chunk",
        "model": "engine-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if generated is not None:
        chunk["usage"] = {"prompt_tokens": 7, "completion_tokens": generated}
    return chunk


# A reply that reasons, answers, and calls a tool, as SGLang's chat endpoint streams
# it: the role first, then chunks whose running count passes over the tokens its
# parser held back, the call in pieces, an empty chunk that finishes, and the usage,
# which alone counts the token that closed the reply.
CALL = [
    chat_chunk({"role": "assistant", "content": ""}, None),
    chat_chunk({"reasoning_content": "Read it first."}, 1),
    chat_chunk({"content": "Reading."}, 3),
    chat_chunk(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_engine",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": ""},
                }
            ]
        },
        6,
    ),
    chat_chunk(
        {
            "tool_calls": [
                {"index": 0, "function": {"arguments": '{"path": "main.py"}'}}
            ]
        },
        9,
    ),
    chat_chunk({}, None, finish="tool_calls"),
    {
        "id": "chatcmpl-engine",
        "object": "chat.completion.chunk",
        "model": "engine-model",
        "choices": [],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    },
]


class RecordingTokenizer(StubTokenizer):
    """Keeps the tools each chat prompt renders with."""

    def __init__(self) -> None:
        self.tools: list = []

    def chat_ids(self, messages, kwargs=None, tools=None):
        self.tools.append(tools)
        return super().chat_ids(messages)


def tool_calls(chunks: list[dict]) -> list[tuple]:
    """Each tool call a chat client received: its id, name, and arguments."""
    calls: dict[int, list] = {}
    for chunk in chunks[:-1]:
        for choice in chunk["choices"]:
            for delta in choice["delta"].get("tool_calls") or ():
                call = calls.setdefault(delta["index"], [None, None, ""])
                call[0] = delta.get("id") or call[0]
                call[1] = delta.get("function", {}).get("name") or call[1]
                call[2] += delta.get("function", {}).get("arguments", "")
    return [tuple(calls[i]) for i in sorted(calls)]


def finish(chunks: list[dict]) -> str | None:
    reasons = [c["finish_reason"] for x in chunks[:-1] for c in x["choices"]]
    return next((r for r in reversed(reasons) if r), None)


async def post(
    service: Service, path: str, body: dict, headers: dict | None = None
) -> httpx.Response:
    """A request through the router, read whole."""
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        response = await client.post(
            path, json={"stream": True, **body}, headers=headers or {}
        )
    await asyncio.sleep(0.01)  # let the boundary flush run
    await service.stop()
    return response


async def json_formats(service: Service) -> bool:
    """Whether the router says it passes JSON reply formats on."""
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        state = (await client.get("/router/state")).json()
    await service.stop()
    return state["json_formats"]


async def status_of(service: Service, path: str, body: dict) -> int:
    """The status a request gets from the router."""
    await service.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(service)), base_url="http://router"
    ) as client:
        response = await client.post(path, json={"stream": True, **body})
    await service.stop()
    return response.status_code


class Tools(unittest.TestCase):
    def test_a_chat_reply_is_relayed_as_the_engine_split_it(self) -> None:
        """The engine's chat endpoint gets the conversation, its tools, and the ids
        the router rendered, and splits the reply in the model's format: the client
        gets its reasoning, answer, and tool calls as the engine wrote them, under
        the router's id and the model it named, with the usage on the last chunk
        alone, and the router counts the tokens the engine's parser held back."""
        seen: list[dict] = []
        service = service_for()
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/chat/completions": capture(seen, CALL)},
        )
        ask = [{"role": "user", "content": "Read it."}]
        chunks = asyncio.run(chat(service, ask, tools=[TOOL], temperature=0.5))
        self.assertEqual(reply(chunks), ("Read it first.", "Reading."))
        self.assertEqual(
            tool_calls(chunks), [("call_engine", "read_file", '{"path": "main.py"}')]
        )
        self.assertEqual(finish(chunks), "tool_calls")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        ids = {chunk["id"] for chunk in chunks[:-1]}
        self.assertEqual(len(ids), 1)
        self.assertNotIn("chatcmpl-engine", ids)
        self.assertEqual({chunk["model"] for chunk in chunks[:-1]}, {"test-model"})
        usage = [chunk["usage"] for chunk in chunks[:-1] if "usage" in chunk]
        self.assertEqual(
            usage,
            [
                {
                    "prompt_tokens": 7,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 4},
                }
            ],
        )
        sent = seen[0]
        self.assertEqual(
            (sent["messages"], sent["tools"], sent["input_ids"], sent["temperature"]),
            (ask, [TOOL], list(range(7)), 0.5),
        )
        self.assertNotIn("prompt", sent)
        self.assertTrue(sent["stream_options"]["continuous_usage_stats"])
        record = service.telemetry.records[0]
        self.assertEqual(
            (record.route, record.output_tokens, len(record.token_ms)),
            ("local", 10, 10),
        )
        self.assertEqual(record.cached_tokens_reported, 4)

    def test_an_engine_that_takes_no_ids_renders_the_conversation_itself(self) -> None:
        seen: list[dict] = []
        service = service_for()
        service.engine.chat_ids_field = None
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/chat/completions": capture(seen, CALL)},
        )
        ask = [{"role": "user", "content": "Read it."}]
        asyncio.run(chat(service, ask, tools=[TOOL]))
        self.assertEqual((seen[0]["messages"], seen[0]["tools"]), (ask, [TOOL]))
        self.assertNotIn("input_ids", seen[0])

    def test_tool_choice_none_renders_no_tools(self) -> None:
        """A request that forbids a call renders no tools, so the model cannot
        call one; auto, the default, renders them."""
        tokenizer = RecordingTokenizer()
        ask = [{"role": "user", "content": "hi"}]
        for choice in ({}, {"tool_choice": "none"}):
            service = service_for()
            service.tokenizer = tokenizer
            asyncio.run(chat(service, ask, tools=[TOOL], **choice))
        self.assertEqual(tokenizer.tools, [service.engine.rendered_tools([TOOL]), None])

    def test_a_template_that_fails_on_a_null_description_gets_an_empty_one(
        self,
    ) -> None:
        """GPT-OSS's template writes every tool's description, and fails on the
        null SGLang leaves for one the client left out: the router renders that
        tool with an empty description rather than refuse the request."""

        class Describing(RecordingTokenizer):
            def chat_ids(self, messages, kwargs=None, tools=None):
                for tool in tools or ():
                    if tool["function"]["description"] is None:
                        super().chat_ids(messages, kwargs, tools)
                        raise TypeError("can only concatenate str to str")
                return super().chat_ids(messages, kwargs, tools)

        bare = {"type": "function", "function": {"name": "now"}}
        service = service_for()
        service.tokenizer = Describing()
        asyncio.run(chat(service, [{"role": "user", "content": "hi"}], tools=[bare]))
        descriptions = [
            t[0]["function"]["description"] for t in service.tokenizer.tools
        ]
        self.assertEqual(descriptions, [None, ""])
        self.assertEqual(service.telemetry.records[0].route, "local")

    def test_what_the_engines_route_cannot_serve_is_refused(self) -> None:
        """A call the router does not force or keep single, and the old functions
        field, get a 400, logged, and never reach the engine."""
        ask = {"messages": [{"role": "user", "content": "hi"}]}
        cases = {
            "required": {**ask, "tools": [TOOL], "tool_choice": "required"},
            "named": {
                **ask,
                "tools": [TOOL],
                "tool_choice": {"type": "function", "function": {"name": "read_file"}},
            },
            "single": {**ask, "tools": [TOOL], "parallel_tool_calls": False},
            "functions": {**ask, "functions": [TOOL["function"]]},
            "json": {**ask, "response_format": {"type": "json_object"}},
        }
        for case, body in cases.items():
            with self.subTest(case=case):
                service = service_for()
                with self.assertLogs("nimbus", level="ERROR"):
                    status = asyncio.run(
                        status_of(service, "/v1/chat/completions", body)
                    )
                self.assertEqual(status, 400)
                self.assertEqual(service.driver.requests, {})

    def test_a_reply_format_the_engine_would_drop_is_refused(self) -> None:
        """An engine that does not hold a reply to a format, here one without a
        grammar backend, gets no response_format, so one other than text is
        refused on either endpoint rather than dropped; text, which asks for
        nothing, is served."""
        schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}}
        for info in (ENGINE_INFO, {**ENGINE_INFO, "grammar_backend": "none"}):
            for path, ask in (
                ("/v1/chat/completions", BODY),
                ("/v1/completions", {"prompt": [1, 2, 3]}),
            ):
                with self.subTest(path=path, info=info):
                    service = service_with(info)
                    with self.assertLogs("nimbus", level="ERROR"):
                        status = asyncio.run(
                            status_of(service, path, {**ask, "response_format": schema})
                        )
                    self.assertEqual(status, 400)
                    self.assertEqual(service.driver.requests, {})
                    service = service_with(info)
                    text = {**ask, "response_format": {"type": "text"}}
                    self.assertEqual(asyncio.run(status_of(service, path, text)), 200)

    def test_a_json_format_goes_to_an_engine_that_holds_the_reply_to_it(self) -> None:
        """SGLang with a grammar backend holds a chat reply to a json_object or
        json_schema format, which /router/state tells a caller, so a chat
        request with one is served and the engine gets the format as the client
        sent it; the completions endpoint, which
        sends the engine a prompt alone, still refuses one, as the chat endpoint
        refuses a format the engine does not know and a json_schema without the
        schema the engine needs."""
        info = {**ENGINE_INFO, "grammar_backend": "xgrammar"}
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": True,
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        }
        self.assertTrue(asyncio.run(json_formats(service_with(info))))
        self.assertFalse(asyncio.run(json_formats(service_with(ENGINE_INFO))))
        for form in (schema, {"type": "json_object"}):
            with self.subTest(form=form["type"]):
                seen: list[dict] = []
                service = service_with(info, seen)
                asyncio.run(
                    chat(
                        service,
                        [{"role": "user", "content": "hi"}],
                        response_format=form,
                    )
                )
                self.assertEqual(seen[0]["response_format"], form)
                self.assertEqual(service.telemetry.records[0].route, "local")
        for path, body in (
            ("/v1/completions", {"prompt": [1, 2, 3], "response_format": schema}),
            ("/v1/chat/completions", {**BODY, "response_format": {"type": "regex"}}),
            (
                "/v1/chat/completions",
                {
                    **BODY,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "answer"},
                    },
                },
            ),
        ):
            with self.subTest(path=path):
                service = service_with(info)
                with self.assertLogs("nimbus", level="ERROR"):
                    status = asyncio.run(status_of(service, path, body))
                self.assertEqual(status, 400)
                self.assertEqual(service.driver.requests, {})


class Context(unittest.TestCase):
    def test_a_prompt_and_limit_past_the_context_are_refused(self) -> None:
        """With the engine serving the model's whole context, no route serves a
        prompt that fills it or a limit past the room it leaves, nor a sim request
        without the length it runs; a limit that just fits is served."""
        room = PROFILE.context_tokens - 7
        cases = [
            ("/v1/completions", {"prompt": [1] * PROFILE.context_tokens}, 400),
            ("/v1/completions", {"prompt": [1] * 7, "max_tokens": room + 1}, 400),
            (
                "/v1/chat/completions",
                {**BODY, "max_completion_tokens": room + 1},
                400,
            ),
            ("/v1/completions", {"prompt": [1] * 7, SIM_FIELD: True}, 400),
            ("/v1/completions", {"prompt": [1] * 7, "max_tokens": room}, 200),
        ]
        for path, body, expected in cases:
            with self.subTest(
                path=path, body={k: v for k, v in body.items() if k != "prompt"}
            ):
                service = service_for()
                if expected == 400:
                    with self.assertLogs("nimbus", level="ERROR"):
                        status = asyncio.run(status_of(service, path, body))
                else:
                    status = asyncio.run(status_of(service, path, body))
                self.assertEqual(status, expected)

    def test_past_only_the_engine_s_context_a_request_is_declined(self) -> None:
        """An engine shorter than the model, as llama.cpp's slots are: a limit past
        the engine's room but within the model's is declined as it arrives,
        whatever the policy, for the caller's remote route, and only one past
        the model's is refused."""
        slots = replace(PROFILE, model_context_tokens=2 * PROFILE.context_tokens)
        room = PROFILE.context_tokens - 7
        for policy in ("eager", "certified_commit"):
            with self.subTest(policy=policy):
                service = service_for(policy)
                service.profile = slots
                body = {**BODY, "max_tokens": room + 1}
                response = asyncio.run(post(service, "/v1/chat/completions", body))
                self.assertEqual(response.status_code, 409)
                self.assertEqual(
                    response.json()["nimbus"]["decision"], "declined_over_context"
                )
                record = service.telemetry.records[0]
                self.assertEqual(
                    (record.route, record.decision),
                    ("remote", "declined_over_context"),
                )
        service = service_for()
        service.profile = slots
        body = {**BODY, "max_tokens": slots.model_context - 7 + 1}
        with self.assertLogs("nimbus", level="ERROR"):
            status = asyncio.run(status_of(service, "/v1/chat/completions", body))
        self.assertEqual(status, 400)


def reply(chunks: list[dict]) -> tuple[str, str]:
    """The reasoning and the answer a chat client received."""
    deltas = [c["choices"][0]["delta"] for c in chunks[:-1] if c["choices"]]
    return (
        "".join(d.get("reasoning_content", "") for d in deltas),
        "".join(d.get("content", "") for d in deltas),
    )


class Template(unittest.TestCase):
    def test_the_template_renders_with_the_request_variables(self) -> None:
        """A client turns Qwen's thinking off, or sets GPT-OSS's reasoning effort,
        with template variables, which the router's render honors."""
        service = service_for()
        service.tokenizer = ThinkingTokenizer()
        asyncio.run(
            chat(
                service,
                [{"role": "user", "content": "hi"}],
                chat_template_kwargs={"enable_thinking": False},
                reasoning_effort="low",
            )
        )
        self.assertEqual(
            service.tokenizer.kwargs,
            [{"enable_thinking": False, "reasoning_effort": "low"}],
        )

    def test_a_conversation_the_template_refuses_gets_a_400(self) -> None:
        service = service_for()
        service.tokenizer = RefusingTokenizer()

        async def run():
            await service.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(service)),
                base_url="http://router",
            ) as client:
                response = await client.post("/v1/chat/completions", json=BODY)
            await service.stop()
            return response

        response = asyncio.run(run())
        self.assertEqual(response.status_code, 400)
        self.assertIn("tags in the content field", response.json()["detail"])

    def test_a_body_that_is_no_json_object_gets_a_400(self) -> None:
        service = service_for()

        async def run():
            await service.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(service)),
                base_url="http://router",
            ) as client:
                responses = [
                    await client.post(path, content=content)
                    for path in ("/v1/chat/completions", "/v1/completions")
                    for content in (b'{"stream": true', b"[1, 2]")
                ]
            await service.stop()
            return responses

        for response in asyncio.run(run()):
            self.assertEqual(response.status_code, 400)
            self.assertIn("JSON object", response.json()["detail"])
        self.assertEqual(service.driver.requests, {})

    def test_a_chat_request_with_an_image_gets_a_400(self) -> None:
        """Only text content is served, so an image never reaches the engine."""
        service = service_for()
        image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        text = {"type": "text", "text": "What is this?"}
        body = {**BODY, "messages": [{"role": "user", "content": [text, image]}]}

        async def run():
            await service.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(service)),
                base_url="http://router",
            ) as client:
                response = await client.post("/v1/chat/completions", json=body)
            await service.stop()
            return response

        with self.assertLogs("nimbus", level="ERROR"):
            response = asyncio.run(run())
        self.assertEqual(response.status_code, 400)
        self.assertIn("image_url", response.json()["detail"])
        self.assertEqual(service.driver.requests, {})


class Burst(SlowSSE):
    """The events at once, as after a stall, then a pause before the stream ends."""

    async def __aiter__(self):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode() + b"\n\n"
        await asyncio.sleep(self.pause_s)
        yield b"data: [DONE]\n\n"


class StepWindows(unittest.TestCase):
    def test_a_window_counts_every_token_a_resident_produced(self) -> None:
        """A stall can deliver a resident's tokens from several steps in one window:
        the router counts each of them."""
        service = service_for()
        tokens = [
            {"choices": [{"index": 0, "text": text, "finish_reason": None}]}
            for text in "abc"
        ]
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/completions": Burst(tokens, 0.2)},
        )

        async def run():
            await service.start()
            stream = service.submit("completions", BODY, [1] * 7, "s1")
            for _ in tokens:
                await stream.__anext__()
            await asyncio.sleep(0.01)  # the window closes
            generated = service.driver.requests["r1"].generated
            await stream.aclose()
            await service.stop()
            return generated

        self.assertEqual(asyncio.run(run()), 3)

    def test_a_chunk_the_engine_merged_counts_all_its_tokens(self) -> None:
        """SGLang merges queued tokens into one chunk when its HTTP side falls
        behind; the running output count it streams says how many."""
        events = [
            {
                "choices": [{"index": 0, "text": text, "finish_reason": None}],
                "usage": {"prompt_tokens": 7, "completion_tokens": count},
            }
            for text, count in (("a", 1), ("bcd", 4))
        ]
        service = service_for()
        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/completions": Burst(events, 0.2)},
        )

        async def run():
            await service.start()
            stream = service.submit("completions", BODY, [1] * 7, "s1")
            for _ in events:
                await stream.__anext__()
            await asyncio.sleep(0.01)  # the window closes
            generated = service.driver.requests["r1"].generated
            await stream.aclose()
            await service.stop()
            return generated

        self.assertEqual(asyncio.run(run()), 4)


class Sending(unittest.TestCase):
    def test_a_stream_starts_inside_its_dispatch(self) -> None:
        """A dispatched stream's first step, which writes its request, runs before
        the dispatch returns, ahead of every callback the loop has queued, where
        Python starts tasks eagerly (3.12 on); on 3.11, at the loop's next
        iteration."""

        async def run():
            order: list[str] = []

            async def stream() -> None:
                order.append("written")
                await asyncio.sleep(0)

            asyncio.get_running_loop().call_soon(order.append, "queued callback")
            task = start_task(stream())
            order.append("dispatched")
            await task
            return order

        order = asyncio.run(run())
        if sys.version_info >= (3, 12):
            self.assertEqual(order, ["written", "dispatched", "queued callback"])
        else:
            self.assertEqual(order, ["dispatched", "queued callback", "written"])


async def collect(stream) -> list[bytes]:
    return [chunk async for chunk in stream]


class TextOnlyTokenizer(Tokenizer):
    """A real tokenizer's place at startup, for a model whose template knows no
    tools: a conversation with them fails to render."""

    def __init__(self) -> None:
        self.rendered = 0

    def chat_ids(self, messages, kwargs=None, tools=None):
        if tools or any(message["role"] == "tool" for message in messages):
            raise TemplateError("conversation roles must alternate user/assistant")
        self.rendered += 1
        return list(range(7))


def serve_unix(args: list[str]) -> None:
    """Run the CLI with real Uvicorn and no model download."""
    with mock.patch(
        "llm_nimbus.server.__main__.Tokenizer", return_value=StubTokenizer()
    ):
        main(args)


@unittest.skipUnless(hasattr(socket, "AF_UNIX"), "requires Unix sockets")
class UnixListener(unittest.TestCase):
    def setUp(self) -> None:
        # A short relative address fits even in a deeply nested checkout.
        folder = self.enterContext(tempfile.TemporaryDirectory(dir="."))
        self.root = Path(os.path.relpath(folder))
        self.path = self.root / "run" / "router.sock"
        profile = self.root / "profile.json"
        PROFILE.write(profile)
        self.args = [
            "--profile",
            str(profile),
            "--engine",
            "generic",
            "--engine-url",
            "http://e",
            "--listen",
            f"unix://{self.path}",
        ]

    def test_binding_claims_the_path_even_before_listen(self) -> None:
        previous = signal.getsignal(signal.SIGTERM)
        with bind_unix_socket(self.path) as sock:
            self.assertTrue(self.path.is_socket())
            with self.assertRaises(OSError), bind_unix_socket(self.path):
                pass
        self.assertEqual(sock.fileno(), -1)
        self.assertFalse(self.path.exists())
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_startup_leaves_every_existing_path_alone(self) -> None:
        file = self.root / "file"
        file.write_bytes(b"keep")
        link = self.root / "link"
        link.symlink_to(file.name)
        dangling = self.root / "dangling"
        dangling.symlink_to("missing")
        leftover = self.root / "old.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.bind(str(leftover))
        for path in (file, link, dangling, leftover):
            with self.subTest(path=path):
                before = path.lstat()
                with self.assertRaises(OSError), bind_unix_socket(path):
                    pass
                self.assertTrue(os.path.samestat(before, path.lstat()))
        self.assertEqual(file.read_bytes(), b"keep")
        self.assertFalse((self.root / "missing").exists())

    def test_shutdown_leaves_a_replacement_file_alone(self) -> None:
        with bind_unix_socket(self.path):
            self.path.unlink()
            self.path.write_bytes(b"keep")
        self.assertEqual(self.path.read_bytes(), b"keep")

    def check_health(self) -> None:
        # Each check opens a fresh connection through the socket path.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(3)
            client.connect(str(self.path))
            client.sendall(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            with HTTPResponse(client) as response:
                response.begin()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read()), {"status": "ok"})

    @contextmanager
    def running_server(self) -> Iterator[None]:
        # Send SIGTERM only to the child running Uvicorn.
        ctx = multiprocessing.get_context("spawn")
        with closing(ctx.Process(target=serve_unix, args=(self.args,))) as server:
            server.start()
            try:
                deadline = time.monotonic() + 10
                while True:
                    try:
                        self.check_health()
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if not server.is_alive() or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.02)
                yield
            finally:
                server.terminate()
                server.join(5)
                if server.is_alive():
                    server.kill()
                    server.join()
                self.assertIn(server.exitcode, (0, 128 + signal.SIGTERM))

    def test_a_second_listener_cannot_displace_uvicorn(self) -> None:
        with self.running_server():
            before = self.path.lstat()
            telemetry = self.root / "second.jsonl"
            with (
                mock.patch("llm_nimbus.server.__main__.uvicorn.run") as run,
                self.assertRaises(SystemExit) as caught,
            ):
                serve_unix([*self.args, "--telemetry", str(telemetry)])
            self.assertIn(str(self.path), str(caught.exception))
            run.assert_not_called()
            self.assertFalse(telemetry.exists())
            self.assertTrue(os.path.samestat(before, self.path.lstat()))
            self.check_health()
        self.assertFalse(self.path.exists())

    def test_sigterm_leaves_another_listeners_socket_alone(self) -> None:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
            with self.running_server():
                self.path.unlink()
                other.bind(str(self.path))
                other.listen()
                replacement = self.path.lstat()
            self.assertTrue(os.path.samestat(replacement, self.path.lstat()))
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(self.path))


class Startup(unittest.TestCase):
    def test_listen_binds_a_tcp_or_unix_socket(self) -> None:
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "profile.json"
            PROFILE.write(path)
            address = Path(os.path.relpath(folder)) / "run" / "router.sock"
            args = ["--profile", str(path), "--engine-url", "http://e"]
            for extra, bind in (
                ([], {"host": "127.0.0.1", "port": 8000}),
                (["--listen", ":9000"], {"host": "127.0.0.1", "port": 9000}),
                (["--listen", "127.0.0.1:0"], {"host": "127.0.0.1", "port": 0}),
                (["--listen", "localhost:1"], {"host": "localhost", "port": 1}),
                (["--listen", "[::1]:8000"], {"host": "::1", "port": 8000}),
                (["--listen", f"unix://{address}"], {"fd": mock.ANY}),
            ):
                with (
                    self.subTest(extra=extra),
                    mock.patch("llm_nimbus.server.__main__.Tokenizer"),
                    mock.patch("llm_nimbus.server.__main__.Upstream"),
                    mock.patch("llm_nimbus.server.__main__.uvicorn.run") as run,
                ):
                    main([*args, *extra])
                    run.assert_called_once_with(
                        mock.ANY, **bind, log_level="info", access_log=False
                    )

    def test_listen_requires_a_socket_path_or_a_valid_port(self) -> None:
        for value in (
            "unix://",
            "unix://   ",
            "unix:///tmp/",
            "unix://.",
            "unix:///tmp/..",
            "unix:///x\x00",
            "unix:///x\x7f",
            "host",
            "host:",
            "8000",
            "host:65536",
            "host:" + "1" * 5_000,
            "host:-1",
            "host:+80",
            "host:８０",
            "host: 80",
            "a b:1",
            "host:port:80",
            "[]:8000",
            "[localhost]:8000",
            "[::1:8000",
            "[2001:db8:::1]:8000",
            "http://host:80",
        ):
            with (
                self.subTest(value=value),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit) as caught,
            ):
                parse_args(
                    ["--profile", "file", "--engine-url", "http://e", "--listen", value]
                )
            self.assertEqual(caught.exception.code, 2)

    def test_a_model_without_tools_skips_the_tool_probe_and_serves(self) -> None:
        """The probe with a tool is for models that take tools: a template that
        cannot render it is warned about, and the server starts on the others."""
        service = service_for()
        service.tokenizer = TextOnlyTokenizer()
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/chat/completions": {"usage": {"prompt_tokens": 7}},
            },
        )

        async def run():
            await service.start()
            await service.stop()

        with self.assertLogs("nimbus", level="INFO") as logs:
            asyncio.run(run())
        self.assertEqual(service.tokenizer.rendered, 2)
        self.assertTrue(
            any("renders no conversation with tools" in m for m in logs.output)
        )
        self.assertTrue(any("2 probes agree with the engine" in m for m in logs.output))

    def test_an_engine_that_refuses_tools_skips_the_tool_probe_and_serves(
        self,
    ) -> None:
        """An engine whose chat endpoint answers a conversation with tools with a
        client error still serves plain chat: the probe with a tool is warned
        about and skipped, and the server starts on the others."""
        service = service_for()
        service.tokenizer = RecordingTokenizer()
        service.tokenizer.__class__ = type(
            "RealTokenizer", (RecordingTokenizer, Tokenizer), {}
        )

        def chat(request: httpx.Request) -> httpx.Response:
            if json.loads(request.content).get("tools"):
                return httpx.Response(400, json={"error": "tools are not supported"})
            return httpx.Response(200, json={"usage": {"prompt_tokens": 7}})

        service.local.http = mock_client(
            "http://engine",
            {"/server_info": ENGINE_INFO, "/v1/chat/completions": chat},
        )

        async def run():
            await service.start()
            await service.stop()

        with self.assertLogs("nimbus", level="INFO") as logs:
            asyncio.run(run())
        self.assertTrue(
            any(
                "the engine refuses a conversation with tools" in m for m in logs.output
            )
        )
        self.assertTrue(any("2 probes agree with the engine" in m for m in logs.output))

    def test_tokenizer_cache_size(self) -> None:
        base = ["--profile", "file", "--engine-url", "http://e"]
        for size in (0, 12):
            args = parse_args([*base, "--tokenizer-cache-mib", str(size)])
            self.assertEqual(args.tokenizer_cache_mib, size)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args([*base, "--tokenizer-cache-mib", "-1"])

    def test_serving_uses_the_profiles_model(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            replace(PROFILE, name="org/model").write(path)
            with (
                mock.patch("llm_nimbus.server.__main__.Tokenizer") as tokenizer,
                mock.patch("llm_nimbus.server.__main__.Service") as service,
                mock.patch("llm_nimbus.server.__main__.Upstream"),
                mock.patch("llm_nimbus.server.__main__.uvicorn.run"),
            ):
                args = ["--profile", str(path), "--engine-url", "http://e"]
                main(args)
                tokenizer.assert_called_once_with(
                    "org/model",
                    factory=None,
                    cache_bytes=128 * 1024**2,
                    precompute_hashes=True,
                )
                self.assertEqual(service.call_args.kwargs["model"], "org/model")
                self.assertEqual(service.call_args.kwargs["poll_interval_s"], 0.5)
                main([*args, "--tokenizer-factory", "local:load"])
                self.assertEqual(tokenizer.call_args.kwargs["factory"], "local:load")
                self.assertEqual(service.call_args.kwargs["model"], "org/model")

    def test_a_profile_without_a_provider_line_needs_the_callers_latency(
        self,
    ) -> None:
        """A new calibration leaves the provider empty. Serving with it warns; a
        request that gives its remote route's latency, inf for none, is served,
        and one that gives nothing gets a 400, since nothing places its cutoff."""
        empty = replace(
            PROFILE.provider, ttft_fixed_ms=0.0, ttft_per_input_token_ms=0.0
        )
        bare = replace(PROFILE, provider=empty)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            bare.write(path)
            with (
                mock.patch("llm_nimbus.server.__main__.Tokenizer"),
                mock.patch("llm_nimbus.server.__main__.Service"),
                mock.patch("llm_nimbus.server.__main__.Upstream"),
                mock.patch("llm_nimbus.server.__main__.uvicorn.run"),
                self.assertLogs("nimbus", level="WARNING") as logs,
            ):
                main(["--profile", str(path), "--engine-url", "http://e"])
        self.assertIn("no latency line", logs.output[0])
        header = "x-nimbus-remote-ttft-ms"
        for headers, status in (({header: "300"}, 200), ({header: "inf"}, 200)):
            with self.subTest(headers=headers):
                service = service_for()
                service.profile = bare
                response = asyncio.run(
                    post(service, "/v1/chat/completions", BODY, headers)
                )
                self.assertEqual(response.status_code, status)
        service = service_for()
        service.profile = bare
        response = asyncio.run(post(service, "/v1/chat/completions", BODY))
        self.assertEqual(response.status_code, 400)
        self.assertIn(header, response.json()["detail"])
        self.assertEqual(service.telemetry.records, [])

    def test_the_flags_of_the_remote_route_are_gone(self) -> None:
        """The router calls no provider, and declining is all it does with a
        request it routes remote, so neither has a flag."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            PROFILE.write(path)
            args = ["--profile", str(path), "--engine-url", "http://e"]
            for flag in (["--provider-url", "http://p"], ["--admission-only"]):
                with (
                    self.subTest(flag=flag[0]),
                    mock.patch("sys.stderr"),
                    self.assertRaises(SystemExit) as caught,
                ):
                    main([*args, *flag])
                self.assertEqual(caught.exception.code, 2)

    def test_serving_refuses_a_profile_without_a_ttft_budget(self) -> None:
        """A new calibration leaves the budget empty, to be set with the provider."""
        empty = replace(PROFILE.slo, ttft_fixed_ms=0.0, ttft_per_token_ms=0.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            replace(PROFILE, slo=empty).write(path)
            with self.assertRaises(SystemExit) as caught:
                main(["--profile", str(path), "--engine-url", "http://e"])
        self.assertIn("no TTFT budget", str(caught.exception))

    def test_serving_forwards_the_kv_events_endpoint_to_sglang_only(self) -> None:
        """--kv-events-endpoint overrides the ZMQ address Sglang subscribes to, and
        is refused on engines that publish no ZMQ cache events or when malformed."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            PROFILE.write(path)
            base = ["--profile", str(path), "--engine-url", "http://e"]
            for extra, expected in (
                ([], None),
                (
                    ["--kv-events-endpoint", "tcp://host.docker.internal:5557"],
                    "tcp://host.docker.internal:5557",
                ),
                (
                    ["--kv-events-endpoint", "ipc:///tmp/cache events/kv.sock"],
                    "ipc:///tmp/cache events/kv.sock",
                ),
            ):
                with (
                    mock.patch("llm_nimbus.server.__main__.Tokenizer"),
                    mock.patch("llm_nimbus.server.__main__.Service") as service,
                    mock.patch("llm_nimbus.server.__main__.Upstream"),
                    mock.patch("llm_nimbus.server.__main__.uvicorn.run"),
                ):
                    main([*base, *extra])
                    engine = service.call_args.args[1]
                    self.assertIsInstance(engine, Sglang)
                    self.assertEqual(engine.kv_events_endpoint, expected)
            with (
                mock.patch("llm_nimbus.server.__main__.Tokenizer"),
                mock.patch("llm_nimbus.server.__main__.Service") as service,
                mock.patch("llm_nimbus.server.__main__.Upstream"),
                mock.patch("llm_nimbus.server.__main__.uvicorn.run"),
            ):
                main([*base, "--engine", "llama.cpp"])
                self.assertIsInstance(service.call_args.args[1], LlamaCpp)
            for rejected in (
                [
                    "--engine",
                    "llama.cpp",
                    "--kv-events-endpoint",
                    "tcp://127.0.0.1:5557",
                ],
                ["--engine", "generic", "--kv-events-endpoint", "tcp://127.0.0.1:5557"],
                ["--kv-events-endpoint", ""],
                ["--kv-events-endpoint", "http://127.0.0.1:5557"],
                ["--kv-events-endpoint", "inproc://kv-events"],
                ["--kv-events-endpoint", "tcp://127.0.0.1:0"],
                ["--kv-events-endpoint", "tcp://[2001:db8:::1]:5557"],
            ):
                for entry in (parse_args, main):
                    with (
                        self.subTest(entry=entry.__name__, rejected=rejected),
                        mock.patch("sys.stderr"),
                        self.assertRaises(SystemExit) as caught,
                    ):
                        entry([*base, *rejected])
                    self.assertEqual(caught.exception.code, 2)


class Declines(unittest.TestCase):
    """The router decides only whether the engine takes a request: one routed
    remote goes back to its caller, declined, and the router calls no provider."""

    HEADER = "x-nimbus-remote-ttft-ms"

    def test_a_request_routed_remote_is_declined_to_its_caller(self) -> None:
        service = declining_service()
        response = asyncio.run(post(service, "/v1/chat/completions", BODY))
        self.assertEqual(response.status_code, 409)
        for header in (
            "X-Nimbus-Local-Request-Id",
            "X-Nimbus-Decision",
            "X-Nimbus-Cached-Tokens-Estimated",
        ):
            self.assertNotIn(header, response.headers)
        declined = response.json()["nimbus"]
        self.assertEqual(declined["decision"], "declined_at_arrival")
        self.assertGreater(declined["ttft_left_ms"], 0.0)
        record = service.telemetry.records[0]
        self.assertEqual(
            (record.route, record.decision, record.token_ms),
            ("remote", "declined_at_arrival", []),
        )
        self.assertEqual(service.driver.requests, {})

    def two_requests(
        self, remote_ttft: str
    ) -> tuple[Service, httpx.Response, httpx.Response]:
        """Two requests 5 ms apart through the cutoff router, each with the given
        remote latency: the second is held behind the first until a 200 ms window
        brings the first's first token to the Router."""
        service = service_for("lazy")
        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": SlowSSE(COMPLETION_EVENTS, pause_s=0.1),
                "/abort_request": {},
            },
        )
        service.step_window_ms = 200.0
        headers = {self.HEADER: remote_ttft}

        async def both() -> tuple[httpx.Response, httpx.Response]:
            await service.start()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(service)),
                base_url="http://router",
            ) as client:
                first = asyncio.create_task(
                    client.post("/v1/chat/completions", json=BODY, headers=headers)
                )
                await asyncio.sleep(0.005)
                second = await client.post(
                    "/v1/chat/completions", json=BODY, headers=headers
                )
                first = await first
            await asyncio.sleep(0.25)  # the window with the first's completion
            await service.stop()
            return first, second

        first, second = asyncio.run(both())
        return service, first, second

    def test_a_held_request_is_declined_at_its_cutoff(self) -> None:
        """The caller's remote route answers in 450 ms, so the cutoff falls 20 ms
        after arrival: the second request is declined then, and the first
        streams from the engine."""
        service, first, second = self.two_requests("450")
        self.assertEqual((first.status_code, second.status_code), (200, 409))
        self.assertEqual(second.json()["nimbus"]["decision"], "declined_at_cutoff")
        self.assertEqual(
            sorted(r.decision for r in service.telemetry.records),
            ["admitted", "declined_at_cutoff"],
        )

    def test_a_caller_with_no_remote_route_keeps_its_request_waiting(self) -> None:
        """A caller that has nowhere else to send a request gives inf: it has no
        cutoff, so the second request waits for the engine and is served."""
        service, first, second = self.two_requests("inf")
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        records = service.telemetry.records
        self.assertEqual([r.decision for r in records], ["admitted", "admitted"])
        self.assertEqual([r.cutoff_ms for r in records], [math.inf, math.inf])

    def test_a_remote_route_too_slow_for_the_budget_declines_at_once(self) -> None:
        """A remote route that answers in 600 ms cannot meet the 500 ms budget
        either, so the cutoff falls before the arrival: the first request finds
        the engine idle and stays, and the second, held, is declined at once."""
        service, first, second = self.two_requests("600")
        self.assertEqual((first.status_code, second.status_code), (200, 409))
        self.assertEqual(second.json()["nimbus"]["decision"], "declined_at_cutoff")
        declined = next(r for r in service.telemetry.records if r.route == "remote")
        self.assertLess(declined.cutoff_ms, declined.arrival_ms)

    def test_the_callers_remote_latency_places_the_cutoff(self) -> None:
        """A local request's cutoff leaves the caller's 100 ms and the 30 ms
        margin; without the header, the profile's 300 ms provider line counts."""
        for headers, remote_ms in (({self.HEADER: "100"}, 100.0), ({}, 300.0)):
            with self.subTest(headers=headers):
                service = service_for()
                response = asyncio.run(
                    post(service, "/v1/chat/completions", BODY, headers)
                )
                self.assertEqual(response.status_code, 200)
                record = service.telemetry.records[0]
                self.assertAlmostEqual(
                    record.ttft_deadline_ms - record.cutoff_ms, remote_ms + 30.0
                )

    def test_a_client_that_leaves_before_its_first_token_is_aborted(self) -> None:
        """The response waits for the first token through a long prefill, and the
        endpoint is not cancelled when its client disconnects: the client leaving
        30 ms in still ends the request then, aborted in the engine."""
        service = service_for()
        sent, aborted = [], []

        class Late(SlowSSE):
            async def __aiter__(self):
                await asyncio.sleep(1.0)
                async for chunk in super().__aiter__():
                    yield chunk

        def completions(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            return httpx.Response(
                200, stream=Late(COMPLETION_EVENTS), headers=SSE_HEADERS
            )

        def abort(request: httpx.Request) -> httpx.Response:
            aborted.append(json.loads(request.content))
            return httpx.Response(200)

        service.local.http = mock_client(
            "http://engine",
            {
                "/server_info": ENGINE_INFO,
                "/v1/completions": completions,
                "/abort_request": abort,
            },
        )
        messages: list[dict] = []
        received = False

        async def receive() -> dict:
            nonlocal received
            if not received:
                received = True
                body = json.dumps(BODY).encode()
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.sleep(0.03)
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("client", 1),
            "server": ("router", 80),
            "root_path": "",
        }

        async def leave() -> float:
            await service.start()
            started = time.perf_counter()
            await create_app(service)(scope, receive, send)
            elapsed = time.perf_counter() - started
            await service.stop()
            return elapsed

        elapsed = asyncio.run(leave())
        self.assertLess(elapsed, 0.5)
        self.assertEqual(aborted, [{"rid": sent[0]["rid"]}])
        self.assertEqual([r.decision for r in service.telemetry.records], ["cancelled"])
        self.assertEqual(service.driver.requests, {})

    def test_a_remote_latency_that_is_no_number_is_refused(self) -> None:
        for value in ("soon", "-5", "nan"):
            with self.subTest(value=value):
                service = service_for()
                response = asyncio.run(
                    post(service, "/v1/chat/completions", BODY, {self.HEADER: value})
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(service.telemetry.records, [])

    def test_the_time_the_caller_held_a_request_comes_off_its_deadline(self) -> None:
        """A caller that held the request 200 ms before sending it leaves it 200 ms
        less of its TTFT budget, as its decline says, and a request the engine
        takes arrived that much before the router received it."""
        held = {"x-nimbus-elapsed-ms": "200"}
        left = []
        for headers in ({}, held):
            service = declining_service()
            response = asyncio.run(post(service, "/v1/chat/completions", BODY, headers))
            self.assertEqual(response.status_code, 409)
            left.append(response.json()["nimbus"]["ttft_left_ms"])
        self.assertAlmostEqual(left[0] - left[1], 200.0, delta=50.0)
        service = service_for()
        asyncio.run(post(service, "/v1/chat/completions", BODY, held))
        record = service.telemetry.records[0]
        waited = record.dispatch_ms - record.arrival_ms
        self.assertTrue(200.0 <= waited < 400.0, waited)

    def test_a_held_time_that_is_no_duration_is_refused(self) -> None:
        for value in ("soon", "-5", "nan", "inf"):
            with self.subTest(value=value):
                service = service_for()
                headers = {"x-nimbus-elapsed-ms": value}
                response = asyncio.run(
                    post(service, "/v1/chat/completions", BODY, headers)
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(service.telemetry.records, [])

    def test_a_record_carries_the_callers_id(self) -> None:
        """Cut to 128 characters; without the header, it has none."""
        for sent, kept in (
            ("gateway-42", "gateway-42"),
            ("x" * 200, "x" * 128),
            (None, None),
        ):
            with self.subTest(sent=sent):
                service = service_for()
                headers = {"x-nimbus-request-id": sent} if sent else {}
                asyncio.run(post(service, "/v1/chat/completions", BODY, headers))
                record = service.telemetry.records[0]
                self.assertEqual(record.caller_request_id, kept)
                self.assertEqual(record.request_id, "r1")

    def test_a_record_carries_what_the_caller_said(self) -> None:
        """The held time and the remote latency as the caller gave them, which the
        record's arrival and cutoff already count; without a header, it has
        neither."""
        said = {"x-nimbus-elapsed-ms": "200", self.HEADER: "350.5"}
        for headers, kept in (
            (said, (200.0, 350.5)),
            ({self.HEADER: "inf"}, (None, math.inf)),
            ({}, (None, None)),
        ):
            with self.subTest(headers=headers):
                service = service_for()
                asyncio.run(post(service, "/v1/chat/completions", BODY, headers))
                record = service.telemetry.records[0]
                self.assertEqual((record.elapsed_ms, record.remote_ttft_ms), kept)

    FIXED = "x-nimbus-remote-ttft-fixed-ms"
    PER_TOKEN = "x-nimbus-remote-ttft-per-token-ms"

    def test_a_callers_line_is_counted_at_the_prompts_exact_tokens(self) -> None:
        """A caller that estimates the prompt from its bytes gives a latency that
        is off by its estimate's error. With the line the latency follows, the
        cutoff counts from the line at the exact count, the count the deadline
        comes from: it falls the line and the margin before the deadline whether
        the caller's own number was low, high, or not given, even when the
        profile itself carries no provider line."""
        from llm_nimbus.calibrate import NO_PROVIDER

        fixed_ms, per_token_ms = 300.0, 2.5
        line = {self.FIXED: "300.0", self.PER_TOKEN: "2.5"}
        no_line_profile = replace(PROFILE, provider=NO_PROVIDER)
        for label, profile, headers in (
            ("estimate low", PROFILE, {self.HEADER: "120", **line}),
            ("estimate high", PROFILE, {self.HEADER: "480", **line}),
            ("line alone, no profile provider", no_line_profile, line),
        ):
            with self.subTest(label):
                service = service_for()
                service.profile = profile
                asyncio.run(post(service, "/v1/chat/completions", BODY, headers))
                record = service.telemetry.records[0]
                self.assertGreater(record.prompt_tokens, 0)
                remote_ms = fixed_ms + per_token_ms * record.prompt_tokens
                self.assertEqual(record.remote_ttft_ms, remote_ms)
                self.assertAlmostEqual(
                    record.ttft_deadline_ms - record.cutoff_ms,
                    remote_ms + service.profile.provider.margin_ms,
                )

    def test_without_a_line_the_cutoff_counts_from_the_callers_number(self) -> None:
        """A caller that sends the one number alone is taken at it, as before."""
        service = service_for()
        asyncio.run(post(service, "/v1/chat/completions", BODY, {self.HEADER: "120"}))
        record = service.telemetry.records[0]
        self.assertEqual(record.remote_ttft_ms, 120.0)
        self.assertAlmostEqual(
            record.ttft_deadline_ms - record.cutoff_ms,
            120.0 + service.profile.provider.margin_ms,
        )

    def test_a_line_makes_no_remote_route_of_none(self) -> None:
        """A latency given as inf says no remote route can take the request, and
        a line beside it changes nothing: the request has no cutoff."""
        service = service_for()
        headers = {self.HEADER: "inf", self.FIXED: "300", self.PER_TOKEN: "2.5"}
        asyncio.run(post(service, "/v1/chat/completions", BODY, headers))
        record = service.telemetry.records[0]
        self.assertEqual(record.remote_ttft_ms, math.inf)
        self.assertEqual(record.cutoff_ms, math.inf)

    def test_half_a_line_or_one_that_is_no_duration_is_refused(self) -> None:
        for headers in (
            {self.FIXED: "300"},
            {self.PER_TOKEN: "2.5"},
            {self.FIXED: "300", self.PER_TOKEN: "-1"},
            {self.FIXED: "inf", self.PER_TOKEN: "2.5"},
            {self.FIXED: "300", self.PER_TOKEN: "nan"},
        ):
            with self.subTest(headers=headers):
                service = service_for()
                response = asyncio.run(
                    post(service, "/v1/chat/completions", BODY, headers)
                )
                self.assertEqual(response.status_code, 400)


class PausedStream:
    """Hold an upstream at dispatch and after the first token."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.first_token = asyncio.Event()
        self.finish = asyncio.Event()

    async def relay(self, stream: AsyncIterator[Chunk]) -> AsyncIterator[Chunk]:
        self.started.set()
        await self.first_token.wait()
        async for chunk in stream:
            yield chunk
            await self.finish.wait()

    def resume(self) -> None:
        self.first_token.set()
        self.finish.set()


@asynccontextmanager
async def serving(
    service: Service, *streams: PausedStream
) -> AsyncIterator[httpx.AsyncClient]:
    """Pause the engine's streams in dispatch order while the app serves."""
    app = create_app(service)
    upstream = service.local.stream
    pending = iter(streams)

    def paused(*args, **kwargs) -> AsyncIterator[Chunk]:
        return next(pending).relay(upstream(*args, **kwargs))

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://router"
        ) as client,
        asyncio.timeout(3),
    ):
        with mock.patch.object(service.local, "stream", paused):
            yield client


async def until(ready: Callable[[], bool]) -> None:
    """Wait for a boundary, dispatch or poll."""
    async with asyncio.timeout(2):
        while not ready():
            await asyncio.sleep(0.001)


def store_prefix(engine: Sglang) -> None:
    """Two pages of one token each."""
    engine.apply(
        [
            {
                "type": "BlockStored",
                "block_hashes": [10, 11],
                "token_ids": [1, 2],
                "block_size": 1,
            }
        ]
    )


class RouterState(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_releases_prompt_arrays_before_the_first_token(self) -> None:
        arrays = []

        def tokenize(*args):
            tokens = np.arange(7, dtype=np.uint32)
            ids = PromptIds(tokens, prefix_hashes(tokens))
            arrays.extend((weakref.ref(ids.tokens), weakref.ref(ids.hashes)))
            return ids

        for path, body, field in (
            ("/v1/chat/completions", BODY, "input_ids"),
            ("/v1/completions", {"prompt": "hello", "stream": True}, "prompt"),
        ):
            arrays.clear()
            seen = []
            service = service_with(ENGINE_INFO, seen)
            service.tokenizer.chat_ids = service.tokenizer.text_ids = tokenize
            stream = PausedStream()
            async with serving(service, stream) as client, asyncio.TaskGroup() as tasks:
                request = tasks.create_task(client.post(path, json=body))
                await stream.started.wait()
                self.assertEqual(service.live["r1"].ids, ())
                self.assertEqual(len(arrays), 2)
                await until(lambda: all(ref() is None for ref in arrays))
                stream.resume()
                self.assertEqual((await request).status_code, 200)
                self.assertEqual(seen[0][field], list(range(7)))

    async def test_the_profile_and_counts_without_an_engine_to_poll(self) -> None:
        service = service_for()
        service.engine = Engine(service.local)
        service.poll_interval_s = 0.5
        service.profile = replace(PROFILE, max_running_requests=4)
        stream = PausedStream()
        async with serving(service, stream) as client, asyncio.TaskGroup() as tasks:
            request = tasks.create_task(client.post("/v1/chat/completions", json=BODY))
            await stream.started.wait()
            stream.first_token.set()
            await until(lambda: bool(service.driver.snapshot().residents))
            state = (await client.get("/router/state")).json()
            snapshot = service.driver.snapshot()
            self.assertEqual(
                state,
                {
                    "now_ms": snapshot.now_ms,
                    "residents": 1,
                    "in_flight": 0,
                    "waiting": 0,
                    "kv_reserved": snapshot.kv_reserved,
                    "kv_capacity": PROFILE.kv_capacity_tokens,
                    "context_tokens": PROFILE.context_tokens,
                    "model_context_tokens": PROFILE.model_context,
                    "model": service.model,
                    "completed": 0,
                    "engine": "generic",
                    "policy": "eager",
                    "max_running_requests": 4,
                    "kv_in_use": snapshot.kv_in_use,
                    "committed_waiting": 0,
                    "slo": {
                        "ttft_fixed_ms": 500.0,
                        "ttft_per_token_ms": 0.09,
                        "ttft_threshold_tokens": 4_000,
                        "tpot_ms": 50.0,
                        "output_allowance_tokens": PROFILE.slo.output_allowance_tokens,
                    },
                    "provider_margin_ms": PROFILE.provider.margin_ms,
                    "capabilities": {"flush": False},
                    "cache_mirror": {"kind": "none"},
                    "engine_sync": {
                        "enabled": False,
                        "load_apart": 0,
                        "last_poll_ok": None,
                        "engine_running": None,
                        "engine_waiting": None,
                        "router_expected": None,
                        "last_success_age_ms": None,
                    },
                    "json_formats": False,
                },
            )
            stream.finish.set()
            self.assertEqual((await request).status_code, 200)
            await until(lambda: not service.live)
            self.assertEqual((await client.get("/router/state")).json()["completed"], 1)

    async def test_a_commitment_leaves_the_waiting_count_at_dispatch(self) -> None:
        """The second prompt loses one of two cached pages while it waits for
        the first prefill. Its commitment survives dispatch, but leaves the queue."""
        service = service_for("certified_commit")
        first, second = PausedStream(), PausedStream()
        async with (
            serving(service, first, second) as client,
            asyncio.TaskGroup() as tasks,
        ):
            store_prefix(service.engine)
            path = "/v1/completions"
            active = tasks.create_task(
                client.post(
                    path, json={"prompt": [9] * 10, "max_tokens": 3, "stream": True}
                )
            )
            await first.started.wait()
            held = tasks.create_task(
                client.post(
                    path,
                    json={"prompt": list(range(1, 9)), "stream": True},
                    headers={"X-Nimbus-Remote-TTFT-Ms": "600"},
                )
            )
            await until(
                lambda: any(r.committed for r in service.driver.snapshot().waiting)
            )
            state = (await client.get("/router/state")).json()
            self.assertEqual(state["engine"], "sglang")
            self.assertEqual(state["capabilities"], {"flush": True})
            self.assertEqual(state["cache_mirror"]["kind"], "zmq")
            self.assertEqual(
                (state["in_flight"], state["waiting"], state["committed_waiting"]),
                (1, 1, 1),
            )
            flush = await client.post("/router/flush")
            self.assertEqual(flush.status_code, 409)
            self.assertEqual(flush.json()["reason"], "the router holds 2 requests")
            self.assertEqual(service.driver.requests["r2"].cached_tokens, 2)
            service.engine.apply([{"type": "BlockRemoved", "block_hashes": [11]}])
            first.resume()
            self.assertEqual((await active).status_code, 200)
            await second.started.wait()
            state = (await client.get("/router/state")).json()
            self.assertEqual(
                (state["in_flight"], state["waiting"], state["committed_waiting"]),
                (1, 0, 0),
            )
            second.resume()
            response = await held
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["X-Nimbus-Local-Request-Id"], "r2")
            self.assertEqual(response.headers["X-Nimbus-Decision"], "committed")
            self.assertEqual(response.headers["X-Nimbus-Cached-Tokens-Estimated"], "1")
            await until(lambda: not service.live)
            self.assertEqual(service.driver.completed, 2)

    async def test_a_released_slot_is_warm_only_after_prefill(self) -> None:
        service, _ = llama_service("eager", slots=1)
        first, second = PausedStream(), PausedStream()
        async with (
            serving(service, first, second) as client,
            asyncio.TaskGroup() as tasks,
        ):
            body = {"prompt": [1, 2, 3], "stream": True, "max_tokens": 3}
            request = tasks.create_task(client.post("/v1/completions", json=body))
            await first.started.wait()
            state = (await client.get("/router/state")).json()
            self.assertEqual(state["engine"], "llama.cpp")
            self.assertEqual(state["capabilities"], {"flush": True})
            self.assertEqual(
                state["cache_mirror"],
                {
                    "kind": "slots",
                    "total_slots": 1,
                    "busy_slots": 1,
                    "warm_slots": 0,
                },
            )
            first.resume()
            self.assertEqual((await request).status_code, 200)
            await until(lambda: not service.live)
            state = (await client.get("/router/state")).json()
            self.assertEqual(
                state["cache_mirror"],
                {
                    "kind": "slots",
                    "total_slots": 1,
                    "busy_slots": 0,
                    "warm_slots": 1,
                },
            )
            again = tasks.create_task(client.post("/v1/completions", json=body))
            await second.started.wait()
            self.assertEqual(service.driver.requests["r2"].cached_tokens, 2)
            again.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await again
            await until(lambda: not service.engine.running)
            state = (await client.get("/router/state")).json()
            self.assertEqual(state["cache_mirror"]["warm_slots"], 0)
            self.assertEqual(state["cache_mirror"]["busy_slots"], 0)

    async def test_the_last_good_sample_ages_through_a_failed_poll(self) -> None:
        service = service_for("lazy")
        service.poll_interval_s = 0.001
        polls = asyncio.Queue()

        async def load() -> tuple[int, int]:
            result = await polls.get()
            if isinstance(result, Exception):
                raise result
            return result

        service.engine.load = load
        stream, queued = PausedStream(), PausedStream()
        async with (
            serving(service, stream, queued) as client,
            asyncio.TaskGroup() as tasks,
        ):
            with mock.patch("llm_nimbus.server.service.time") as clock:
                clock.monotonic.return_value = 10.0
                before = (await client.get("/router/state")).json()["engine_sync"]
                self.assertTrue(before["enabled"])
                self.assertIsNone(before["last_poll_ok"])
                await polls.put((4, 1))
                await until(lambda: service.last_poll_ok is True)
                first = (await client.get("/router/state")).json()["engine_sync"]
                self.assertEqual(
                    first,
                    {
                        "enabled": True,
                        "last_poll_ok": True,
                        "load_apart": 1,
                        "engine_running": 4,
                        "engine_waiting": 1,
                        "router_expected": 0,
                        "last_success_age_ms": 0.0,
                    },
                )
                clock.monotonic.return_value = 11.25
                aged = (await client.get("/router/state")).json()
                self.assertEqual(aged["now_ms"], 0)
                self.assertEqual(aged["engine_sync"]["last_success_age_ms"], 1_250.0)
                request = tasks.create_task(
                    client.post(
                        "/v1/completions", json={"prompt": [1] * 5, "stream": True}
                    )
                )
                await stream.started.wait()
                # The engine sees only the first request. The second waits
                # without a commitment and must not enter the load comparison.
                held = tasks.create_task(
                    client.post(
                        "/v1/chat/completions",
                        json=BODY,
                        headers={"X-Nimbus-Remote-TTFT-Ms": "inf"},
                    )
                )
                await until(lambda: bool(service.driver.snapshot().waiting))
                state = (await client.get("/router/state")).json()
                self.assertEqual((state["waiting"], state["committed_waiting"]), (1, 0))
                with self.assertLogs("nimbus", level="WARNING"):
                    await polls.put(OSError("poll failed"))
                    await until(lambda: service.last_poll_ok is False)
                failed = (await client.get("/router/state")).json()["engine_sync"]
                self.assertEqual(
                    failed,
                    {**first, "last_poll_ok": False, "last_success_age_ms": 1_250.0},
                )
                await polls.put((1, 0))
                await until(lambda: service.last_poll_ok is True)
                recovered = (await client.get("/router/state")).json()["engine_sync"]
                self.assertEqual(
                    recovered,
                    {
                        **first,
                        "engine_running": 1,
                        "engine_waiting": 0,
                        "router_expected": 1,
                        "load_apart": 0,
                    },
                )
                await polls.put(None)
                await until(lambda: service.last_poll_ok is False)
                empty = (await client.get("/router/state")).json()["engine_sync"]
                self.assertEqual(empty, {**recovered, "last_poll_ok": False})
            stream.resume()
            queued.resume()
            self.assertEqual((await request).status_code, 200)
            self.assertEqual((await held).status_code, 200)
            await until(lambda: not service.live)

    async def test_external_cancel_at_first_chunk_handoff_cleans_up(self) -> None:
        service = service_for()
        app = create_app(service)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                base_url="http://local",
                transport=httpx.ASGITransport(app=app),
            ) as client,
        ):
            original = service.local.stream
            paused = asyncio.Event()
            cancellation = asyncio.Event()

            def cancel() -> None:
                request.cancel()
                cancellation.set()

            async def delayed(*args: object, **kwargs: object) -> AsyncIterator[object]:
                await asyncio.sleep(0)
                async for chunk in original(*args, **kwargs):
                    yield chunk
                    if not cancellation.is_set():
                        asyncio.get_running_loop().call_soon(cancel)
                        await paused.wait()

            service.local.stream = delayed  # type: ignore[method-assign]
            request = asyncio.create_task(
                client.post(
                    "/v1/completions", json={"prompt": [1, 2, 3], "stream": True}
                )
            )
            await asyncio.wait_for(cancellation.wait(), 2)
            await until(lambda: request.done() and not service.live)
            self.assertTrue(request.cancelled())
            self.assertEqual(list(service.engine.rids), [])
            paused.set()
            with self.assertRaises(asyncio.CancelledError):
                await request
            self.assertEqual(
                [r.decision for r in service.telemetry.records],
                ["cancelled"],
            )
            self.assertIn(service.telemetry.records[0].output_tokens, {0, 1})

    async def test_cancel_during_first_body_send_releases_immediately(self) -> None:
        for spec in ("2.3", "2.4"):
            for stop_at in ("http.response.start", "http.response.body"):
                with self.subTest(spec=spec, stop_at=stop_at):
                    service = service_for()
                    app = create_app(service)
                    async with app.router.lifespan_context(app):
                        recv: asyncio.Queue[dict[str, object]] = asyncio.Queue()
                        recv.put_nowait(
                            {
                                "type": "http.request",
                                "body": b'{"prompt":[1,2,3],"stream":true}',
                                "more_body": False,
                            }
                        )
                        scope = {
                            "type": "http",
                            "asgi": {"version": "3.0", "spec_version": spec},
                            "http_version": "1.1",
                            "method": "POST",
                            "path": "/v1/completions",
                            "query_string": b"",
                            "headers": [(b"content-type", b"application/json")],
                        }
                        reached = asyncio.Event()

                        async def send(
                            event: dict[str, object],
                            target: str = stop_at,
                            gate: asyncio.Event = reached,
                        ) -> None:
                            if event["type"] == target:
                                gate.set()
                                await asyncio.Future()

                        original = service.local.stream

                        async def paused(
                            *args: object,
                            source: Callable[..., AsyncIterator[object]] = original,
                            **kwargs: object,
                        ) -> AsyncIterator[object]:
                            async for chunk in source(*args, **kwargs):
                                yield chunk
                                await asyncio.Future()

                        service.local.stream = paused  # type: ignore[method-assign]
                        req = asyncio.create_task(app(scope, recv.get, send))
                        await asyncio.wait_for(reached.wait(), 2)
                        req.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await req
                        await until(
                            lambda s=service: not s.live and not s.driver.requests
                        )
                        self.assertEqual(list(service.engine.rids), [])


if __name__ == "__main__":
    unittest.main()
