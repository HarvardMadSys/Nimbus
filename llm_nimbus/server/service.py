"""The ASGI app and the asyncio layer that feeds the Router, through the library's
driver: the OpenAI-compatible API in, streamed tokens out. It tokenizes each prompt
given as text in a worker thread, a chat prompt through the template, asks the
engine how much of the prompt it holds, hands the driver each request's arrival,
its stream's tokens and end, and its cancel, and the driver coalesces one decode
step's tokens into one boundary and fires the Router's timers; it relays each
response the engine serves to its client, a chat reply as the engine's chat
endpoint split it, declines back to its caller each request the Router routes
remote, which the caller serves on a remote route of its own, and writes one
telemetry record per request from the summary the driver settles."""

from __future__ import annotations

import asyncio
import logging
import math
import socket
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import httpx
import msgspec
import orjson
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError

from llm_nimbus.driver import Nimbus
from llm_nimbus.engines.sglang import PromptIds
from llm_nimbus.profile import Profile
from llm_nimbus.router import Route
from llm_nimbus.server.engines import Engine, Sglang
from llm_nimbus.server.leases import Acquire, LeaseEntry, LeaseServer
from llm_nimbus.server.telemetry import Record, Telemetry
from llm_nimbus.server.tokenizer import (
    Tokenizer,
    described,
    template_kwargs,
    template_tools,
)
from llm_nimbus.server.upstream import Chunk, Usage, tokens_in

log = logging.getLogger("nimbus")
request_log = logging.getLogger("nimbus.requests")

# Sampling parameters forwarded to the engine as the client sent them.
FORWARDED = (
    "temperature",
    "top_p",
    "top_k",
    "stop",
    "seed",
    "ignore_eos",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
)
# What a chat request sends the engine's chat endpoint besides: the conversation and
# its template variables, which the engine reads to split the reply into reasoning,
# answer, and tool calls in the model's format, and to stop it where the template
# does.
CHAT_FORWARDED = (
    "messages",
    "tools",
    "tool_choice",
    "chat_template_kwargs",
    "reasoning_effort",
)
# The response formats a chat request may carry to an engine whose chat endpoint
# holds its reply to them.
JSON_FORMATS = ("json_object", "json_schema")
# A sim request's flag: its max_tokens is the length its response runs, which the
# engine gets with ignore_eos, and which the router does not plan with.
SIM_FIELD = "nimbus_sim"
DONE = b"data: [DONE]\n\n"
# The header in which the caller gives its remote route's expected first-token
# latency, in milliseconds, inf where it has none for the request, and the status
# of a request declined back to it, a client error that a gateway's circuit
# breaker does not count against the engine.
REMOTE_TTFT_HEADER = "x-nimbus-remote-ttft-ms"
DECLINED_STATUS = 409
# The line the caller's remote latency follows, a fixed part in milliseconds
# and a time per prompt token, for a caller that counts the prompt only
# roughly. Given both, the latency is the line at the prompt's exact count, the
# count the request's deadline comes from.
REMOTE_TTFT_FIXED_HEADER = "x-nimbus-remote-ttft-fixed-ms"
REMOTE_TTFT_PER_TOKEN_HEADER = "x-nimbus-remote-ttft-per-token-ms"
# How long the caller held the request before it sent it, in milliseconds, which
# the request's deadline counts from, and the caller's own id for the request,
# which its record carries, cut to this length.
ELAPSED_HEADER = "x-nimbus-elapsed-ms"
CALLER_ID_HEADER = "x-nimbus-request-id"
CALLER_ID_LENGTH = 128


def output_limit(body: Mapping[str, Any]) -> int | None:
    """The client's output limit, under either of its OpenAI names."""
    return body.get("max_completion_tokens") or body.get("max_tokens")


def planning_limit(body: Mapping[str, Any]) -> int | None:
    """The output limit the router plans with: the client's, or none for a sim
    request, whose limit is its response's exact length, which a real client cannot
    know, so the router plans the allowance of a request without a limit."""
    return None if body.get(SIM_FIELD) else output_limit(body)


def sim_problem(body: Mapping[str, Any]) -> str | None:
    """Why a sim request cannot run, or None: it needs the length to run."""
    if body.get(SIM_FIELD) and not output_limit(body):
        return f"a {SIM_FIELD} request needs max_tokens, the length of its response"
    return None


def non_text_parts(messages: list[Any]) -> list[str]:
    """The kinds of content part other than text in a chat request's messages."""
    return sorted(
        {
            str(part.get("type"))
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") != "text"
        }
    )


def unsupported_format(body: Mapping[str, Any], formats: bool = False) -> str | None:
    """Why the router refuses a request's response_format, or None: text asks for
    nothing, and JSON, json_object or json_schema, goes on to an engine whose chat
    endpoint holds the reply to it, as formats says (Engine.formats_replies); the
    local route sends the engine no other format, so it would be dropped without a
    word."""
    form = body.get("response_format")
    kind = form.get("type") if isinstance(form, Mapping) else None
    if form is None or kind == "text":
        return None
    if not formats:
        return "response_format is not supported: only text replies are"
    if kind not in JSON_FORMATS:
        return "response_format must be text, json_object, or json_schema"
    spec = form.get("json_schema")
    if kind == "json_schema" and not (
        isinstance(spec, Mapping)
        and isinstance(spec.get("name"), str)
        and isinstance(spec.get("schema"), Mapping)
    ):
        # SGLang refuses a json_schema format without both, which another route
        # may serve, and its refusal would reach the client inside the stream.
        return "a json_schema response_format needs a name and a schema"
    return None


def unsupported(body: Mapping[str, Any], formats: bool = False) -> str | None:
    """Why the router refuses a chat request, or None: what the engine's route
    does not serve as asked gets a 400, for its caller to send elsewhere."""
    # Images, and every other content part but text, are not supported for now:
    # the engine runs the token ids the router rendered, so an image would reach
    # it as a placeholder token without its pixels.
    parts = non_text_parts(body["messages"])
    if parts:
        return f"only text content is supported, not {', '.join(parts)}"
    if "functions" in body or "function_call" in body:
        return "functions and function_call are not supported: send tools"
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        return "tool_choice must be auto or none: the router does not force a call"
    if body.get("parallel_tool_calls") is False:
        return "parallel_tool_calls false is not supported: a reply may make several"
    return unsupported_format(body, formats)


def over_context(prompt: int, limit: int | None, context: int) -> str | None:
    """Why a prompt and the client's output limit do not fit the context, or None:
    a prompt that leaves no room for a token, or a limit past the room it leaves.
    Against the model's context, no route serves them; one past only the
    engine's is declined to its caller (Profile.holds)."""
    if prompt >= context:
        return f"the prompt's {prompt} tokens fill the {context}-token context"
    if limit is not None and prompt + limit > context:
        return (
            f"the prompt's {prompt} tokens and an output limit of {limit} exceed "
            f"the {context}-token context"
        )
    return None


def start_task(coroutine: Coroutine[Any, Any, None]) -> asyncio.Task:
    """A task that runs its first step now, to its first wait, where Python starts
    tasks eagerly (3.12 on): a stream's request is then written before the loop
    runs another callback, the decisions of other timers due with it included. On
    3.11 its first step waits for the loop's next iteration."""
    loop = asyncio.get_running_loop()
    if sys.version_info >= (3, 12):
        return asyncio.Task(coroutine, loop=loop, eager_start=True)
    return loop.create_task(coroutine)


@dataclass(frozen=True, slots=True)
class LocalAdmission:
    """What the router knew as it dispatched a request to the engine."""

    request_id: str
    decision: str
    cached_tokens_estimated: int


@dataclass(slots=True)
class AdmissionBox:
    """The admission stays with the response even if the stream has ended."""

    local: LocalAdmission | None = None


@dataclass(slots=True)
class Live:
    """A request's runtime: its client body and queue, the stream task serving it,
    and every token's arrival time."""

    kind: str  # "chat" or "completions"
    body: dict[str, Any]
    ids: Sequence[int]
    queue: asyncio.Queue
    task: asyncio.Task | None = None
    # When the request was written to the engine.
    sent_ms: float = math.inf
    token_ms: list[float] = field(default_factory=list)
    usage: Usage | None = None
    # The caller's own id for the request.
    caller_id: str | None = None
    # How long the caller said it held the request, and the remote first-token
    # latency its cutoff counts from, the caller's number or its line at the
    # prompt's count; None for one it did not give.
    elapsed_ms: float | None = None
    remote_ttft_ms: float | None = None
    admission: AdmissionBox | None = None

    @property
    def cached_tokens_reported(self) -> int | None:
        return self.usage.cached_tokens if self.usage else None

    def mark_sent(self, now_ms: float) -> None:
        self.sent_ms = now_ms

    def json_ids(self) -> list[int]:
        """Expand compact ids only for an endpoint that takes them."""
        if isinstance(self.ids, PromptIds):
            return self.ids.tokens.tolist()
        return self.ids if isinstance(self.ids, list) else list(self.ids)


@dataclass(frozen=True, slots=True)
class Declined:
    """A request declined back to its caller: why it took the remote route, and
    how much of its TTFT budget is left."""

    request_id: str
    decision: str
    ttft_left_ms: float

    def body(self) -> dict[str, Any]:
        """An OpenAI-style error, with what the caller needs to send it on."""
        return {
            "error": {
                "message": "the engine declines this request; send it remote",
                "type": "nimbus_declined",
                "code": self.decision,
            },
            "nimbus": {
                "request_id": self.request_id,
                "decision": self.decision,
                "ttft_left_ms": self.ttft_left_ms,
            },
        }


class Service:
    """Owns the driver, the engine, and the engine's upstream; the app calls
    submit. It decides only whether the engine takes each request: one the Router
    sends remote goes back to its caller, which owns the remote route, declined."""

    # The engine's load snapshot and the router's count must stay LOAD_TOLERANCE
    # requests or more apart for LOAD_POLLS polls in a row, 20 seconds at the
    # default interval, before the router warns: single polls disagree often, with
    # requests in transit between the two and a snapshot the engine takes mid-pass,
    # while a request one of them lost stays lost.
    LOAD_TOLERANCE = 3
    LOAD_POLLS = 40
    FLUSH_TIMEOUT_S = 10.0

    def __init__(
        self,
        profile: Profile,
        engine: Engine,
        tokenizer: Tokenizer | None,
        telemetry: Telemetry,
        *,
        policy: str,
        model: str,
        poll_interval_s: float,
        lease_socket: Path | str | socket.socket | None = None,
        lease_idle_timeout_s: float = 300.0,
    ) -> None:
        self.profile = profile
        self.policy = policy
        self.model = model
        self.poll_interval_s = poll_interval_s
        # The polls in a row in which the engine's load and the router's count were
        # apart.
        self.load_apart = 0
        self.last_poll_ok: bool | None = None
        self.engine_running: int | None = None
        self.engine_waiting: int | None = None
        self.router_expected: int | None = None
        self.last_success_s: float | None = None
        # The driver holds the Router, keeps its timers, and gathers a local
        # stream's tokens into boundaries. It has no event loop until start, which
        # builds it again on the profile the engine reads back.
        self.driver = self._new_driver()
        self.engine = engine
        self.local = engine.upstream
        # Whether the engine's chat endpoint holds a reply to a JSON
        # response_format, which start reads from the engine's configuration.
        self.formats = False
        self.tokenizer = tokenizer
        self.telemetry = telemetry
        self.live: dict[str, Live] = {}
        self.lease_socket = lease_socket
        self.lease_idle_timeout_s = lease_idle_timeout_s
        self._check_leases()
        self.boot_id = uuid.uuid4().hex
        self.lease_server: LeaseServer | None = None
        self.leases: dict[str, LeaseEntry] = {}
        self.stopping = False
        self.flush_timeout_s = self.FLUSH_TIMEOUT_S
        self.flush_task: asyncio.Task[bool] | None = None
        self.flush_done = asyncio.Event()
        self.flush_done.set()
        self.connections_handle: asyncio.Handle | None = None
        self.counter = 0
        self.poll_task: asyncio.Task | None = None

    def _new_driver(
        self,
        loop: asyncio.AbstractEventLoop | None = None,
        step_window_ms: float | None = None,
    ) -> Nimbus:
        """A driver for the profile and the policy, which calls the service back."""
        return Nimbus(
            self.profile,
            self.policy,
            on_dispatch=self._dispatch,
            on_applied=self._applied,
            on_settled=self._settled,
            loop=loop,
            step_window_ms=step_window_ms,
        )

    # The driver's event loop and boundary window are the service's.

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self.driver.loop

    @loop.setter
    def loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self.driver.loop = loop

    @property
    def step_window_ms(self) -> float:
        return self.driver.step_window_ms

    @step_window_ms.setter
    def step_window_ms(self, window_ms: float) -> None:
        self.driver.step_window_ms = window_ms

    # Clock and lifecycle ---------------------------------------------------------

    def now_ms(self) -> float:
        return self.loop.time() * 1_000.0

    def _check_leases(self) -> None:
        if self.lease_socket is not None and not isinstance(self.engine, Sglang):
            raise ValueError("--lease-socket is only for --engine sglang")
        if not 0 <= self.lease_idle_timeout_s < math.inf:
            raise ValueError("--lease-idle-timeout must be finite and nonnegative")

    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        try:
            self._check_leases()
            if self.lease_socket is not None:
                self.lease_server = LeaseServer(self)
                self.lease_server.bind()
            await self._start_engine()
            if self.lease_server is not None:
                await self.lease_server.start()
        except BaseException:
            await self.stop()
            raise

    async def _start_engine(self) -> None:
        self.local.clock = self.loop.time
        info = await self.engine.info()
        self.profile = self.engine.read_back(info, self.profile)
        self.driver = self._new_driver(self.loop, self.step_window_ms)
        for warning in self.engine.warnings(info, self.profile):
            log.warning("engine contract: %s", warning)
        log.info(
            "profile after read-back, for %s: kv %d tokens, context %d of the "
            "model's %d, running cap %s, chunk %s, page %d, %s, %d steps ahead, "
            "provider margin %g ms",
            self.profile.workload,
            self.profile.kv_capacity_tokens,
            self.profile.context_tokens,
            self.profile.model_context,
            self.profile.max_running_requests,
            self.profile.chunk_size_tokens,
            self.profile.page_size,
            "mixed passes" if self.profile.mixes else "prefill first",
            self.profile.steps_ahead,
            self.profile.provider.margin_ms,
        )
        if self.profile.mixes and not self.profile.step.mixed_calibrated:
            log.warning(
                "the profile was calibrated without mixing, so each mixed pass is "
                "planned as a decode step plus its prompt pieces; calibrate it "
                "against this engine to measure mixed passes"
            )
        problems = self.contract_problems(info)
        for problem in problems:
            log.error("engine contract: %s", problem)
        if problems:
            raise RuntimeError("the engine does not keep the contract; see the log")
        self.formats = self.engine.formats_replies(info)
        log.info(
            "JSON response formats: %s",
            "passed on, since the engine's chat endpoint holds a reply to them"
            if self.formats
            else "refused, since the engine does not hold a reply to them",
        )
        # An engine whose cache events arrive at any time reports lost caches as
        # they happen, not only when a request is sent.
        self.engine.on_lost = self._lose_caches
        await self.engine.start(info)
        await self._probe_tokenizer()
        if self.poll_interval_s > 0 and self.engine.can_poll_load:
            self.poll_task = asyncio.create_task(self._poll_forever())

    PROBE_TOOL: ClassVar[dict[str, Any]] = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    # Each probe's messages and tools: one turn, several with a system message,
    # and a tool's call and result in the history with the tool on offer.
    PROBES: ClassVar[
        tuple[tuple[list[dict[str, Any]], list[dict[str, Any]] | None], ...]
    ] = (
        ([{"role": "user", "content": "Say hello."}], None),
        (
            [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "Name three colors, comma separated."},
                {"role": "assistant", "content": "Red, green, blue."},
                {"role": "user", "content": "And three more?"},
            ],
            None,
        ),
        (
            [
                {"role": "user", "content": "What does main.py print?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_probe",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "main.py"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_probe",
                    "content": 'print("hello")',
                },
                {"role": "user", "content": "And test.py?"},
            ],
            [PROBE_TOOL],
        ),
    )

    def chat_ids(
        self,
        messages: list[dict[str, Any]],
        kwargs: Mapping[str, Any] | None,
        tools: list[Any] | None,
    ) -> Sequence[int]:
        """A chat prompt's ids, with its tools as the engine's chat endpoint hands
        them to the template. A template that fails on them so renders them with
        an empty description where they have none: GPT-OSS's writes every tool's,
        and fails on the null SGLang leaves for one the client left out."""
        rendered = self.engine.rendered_tools(tools)
        try:
            return self.tokenizer.chat_ids(messages, kwargs, rendered)
        except (TemplateError, TypeError):
            filled = [described(tool) for tool in rendered or ()]
            if filled == (rendered or []):
                raise
            return self.tokenizer.chat_ids(messages, kwargs, filled)

    async def _probe_tokenizer(self) -> None:
        """The router's ids must be the engine's: each probe conversation goes
        through the engine's chat endpoint with one output token, the engine
        rendering it by itself, and its reported prompt count must equal the
        router's. A chat request then runs the ids the router rendered, so this
        is what says the engine would have rendered the same prompt. A model
        whose template renders no conversation with tools, or an engine that
        refuses one with a client error, skips that probe with a warning: the
        server still serves the requests without tools."""
        if not isinstance(self.tokenizer, Tokenizer):
            return
        agreed = 0
        for messages, tools in self.PROBES:
            asks = {"tools": tools} if tools else {}
            try:
                ours = len(self.chat_ids(messages, None, template_tools(asks)))
            except (TemplateError, TypeError, ValueError) as error:
                if not tools:
                    raise
                log.warning(
                    "tokenizer parity: the chat template renders no conversation "
                    "with tools (%s), so requests that carry them will get a 400",
                    error,
                )
                continue
            response = await self.local.http.post(
                "/v1/chat/completions",
                json={"model": self.model, "messages": messages, "max_tokens": 1}
                | asks,
            )
            if tools and 400 <= response.status_code < 500:
                log.warning(
                    "tokenizer parity: the engine refuses a conversation with tools "
                    "(%d: %s), so requests that carry them will fail locally",
                    response.status_code,
                    response.text[:200],
                )
                continue
            response.raise_for_status()
            theirs = int(response.json()["usage"]["prompt_tokens"])
            if ours != theirs:
                raise RuntimeError(
                    f"tokenizer parity: the router counts {ours} prompt tokens, "
                    f"the engine {theirs}, for {messages!r} with tools {tools!r}"
                )
            agreed += 1
        log.info("tokenizer parity: %d probes agree with the engine", agreed)

    async def stop(self) -> None:
        self.stopping = True
        if self.flush_task is not None:
            self.flush_task.cancel()
            await asyncio.gather(self.flush_task, return_exceptions=True)
        self.driver.close()
        if self.lease_server is not None:
            await self.lease_server.stop()
            self.lease_server = None
        if self.poll_task is not None:
            self.poll_task.cancel()
            await asyncio.gather(self.poll_task, return_exceptions=True)
        if self.connections_handle is not None:
            self.connections_handle.cancel()
        streams = []
        for request_id, live in self.live.items():
            if live.task is not None and not live.task.done():
                self._stop_stream(request_id, live)
                streams.append(live.task)
        await asyncio.gather(*streams, return_exceptions=True)
        # Settle completed streams at shutdown time, without firing cutoffs.
        self.driver.flush()
        for request_id, live in list(self.live.items()):
            self.engine.release(request_id)
            self.driver.cancel(request_id)
            self._record(request_id, live, ended="cancelled")
            live.queue.put_nowait(None)
        # The engine sends its aborts before the client closes.
        await self.engine.stop()
        await self.local.aclose()
        self.telemetry.close()

    # Requests ------------------------------------------------------------------

    async def wait_for_flush(self) -> None:
        """A second flush can start before the first one's waiters resume."""
        while self.flush_task is not None:
            await self.flush_done.wait()

    def next_request_id(self) -> str:
        """HTTP streams and leases share the driver's request ids."""
        self.counter += 1
        return f"r{self.counter}"

    def remote_ttft(
        self,
        prompt_tokens: int,
        remote_ms: float | None,
        fixed_ms: float | None,
        per_token_ms: float | None,
    ) -> float | None:
        """The caller's latency at the exact prompt length, inf for no remote
        route, or None to use the profile's provider line."""
        for name, value, top in (
            (REMOTE_TTFT_HEADER, remote_ms, math.inf),
            (REMOTE_TTFT_FIXED_HEADER, fixed_ms, sys.float_info.max),
            (REMOTE_TTFT_PER_TOKEN_HEADER, per_token_ms, sys.float_info.max),
        ):
            if value is not None and not 0 <= value <= top:
                raise ValueError(f"{name} must be milliseconds")
        if fixed_ms is None and per_token_ms is None:
            if remote_ms is None:
                provider = self.profile.provider
                if not (provider.ttft_fixed_ms or provider.ttft_per_input_token_ms):
                    raise ValueError(
                        f"send {REMOTE_TTFT_HEADER}: the profile gives the provider "
                        "no latency line to place the cutoff with"
                    )
            return remote_ms
        if fixed_ms is None or per_token_ms is None:
            raise ValueError(
                f"{REMOTE_TTFT_FIXED_HEADER} and {REMOTE_TTFT_PER_TOKEN_HEADER} "
                "come together"
            )
        if remote_ms == math.inf:
            return remote_ms
        return fixed_ms + per_token_ms * prompt_tokens

    async def prepare_lease(
        self, request: Acquire
    ) -> tuple[int, Sequence[int], float | None]:
        """The prompt length, the ids the engine can claim and the caller's
        latency. A caller that counts an image gives only the ids before it."""
        forms = (request.ids, request.prompt_tokens, request.prompt, request.messages)
        if sum(form is not None for form in forms) != 1:
            raise ValueError(
                "give exactly one of ids, prompt_tokens, prompt or messages"
            )
        if request.prefix_ids is not None and request.prompt_tokens is None:
            raise ValueError("prefix_ids needs prompt_tokens")
        if request.max_tokens is not None and request.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        body = msgspec.structs.asdict(request)
        if problem := sim_problem(body):
            raise ValueError(problem)
        ids: Sequence[int]
        if request.ids is not None or request.prompt_tokens is not None:
            ids = request.ids if request.ids is not None else request.prefix_ids or []
            if any(t < 0 or t >= 2**64 for t in ids):
                raise ValueError("token ids must be unsigned 64-bit integers")
        elif request.prompt is not None:
            if self.tokenizer is None:
                raise RuntimeError("no tokenizer loaded")
            ids = await self.loop.run_in_executor(
                None, self.tokenizer.text_ids, request.prompt
            )
        else:
            if not request.messages:
                raise ValueError("messages must be a nonempty list")
            if non_text_parts(request.messages):
                raise ValueError(
                    "for non-text content send prompt_tokens and prefix_ids"
                )
            if self.tokenizer is None:
                raise RuntimeError("no tokenizer loaded")
            ids = await self.tokenize_chat(body)
        prompt = (
            request.prompt_tokens if request.prompt_tokens is not None else len(ids)
        )
        if len(ids) > prompt:
            raise ValueError("prefix_ids cannot exceed prompt_tokens")
        if prompt < 1:
            raise ValueError("the prompt must have at least one token")
        if problem := over_context(
            prompt, request.max_tokens, self.profile.model_context
        ):
            raise ValueError(problem)
        remote = self.remote_ttft(
            prompt,
            request.remote_ttft_ms,
            request.remote_ttft_fixed_ms,
            request.remote_ttft_per_token_ms,
        )
        return prompt, ids, remote

    async def tokenize_chat(self, body: Mapping[str, Any]) -> Sequence[int]:
        """Render and count the conversation off the event loop."""
        kwargs = template_kwargs(body)
        try:
            return await asyncio.get_running_loop().run_in_executor(
                None, self.chat_ids, body["messages"], kwargs, template_tools(body)
            )
        except (TemplateError, TypeError, ValueError) as error:
            raise ValueError(
                f"the chat template refused the messages: {error}"
            ) from error

    async def submit(
        self,
        kind: str,
        body: dict[str, Any],
        ids: Sequence[int],
        session_id: str | None,
        received_ms: float | None = None,
        remote_ttft_ms: float | None = None,
        caller_id: str | None = None,
        elapsed_ms: float | None = None,
        *,
        admission: AdmissionBox | None = None,
    ) -> AsyncIterator[bytes | Declined]:
        """Admit a request and stream its response to the client, or, declined,
        a Declined for its caller. Its deadline counts from received_ms, when the
        router received it, before its prompt was tokenized, from now when not
        given; and its cutoff from remote_ttft_ms, the caller's remote first-token
        latency, inf where the caller has no remote route for it, or the
        profile's provider line when not given. Its record carries caller_id,
        the caller's own id for it, remote_ttft_ms, and elapsed_ms, how long the
        caller said it held the request before received_ms."""
        if self.stopping:
            return
        await self.wait_for_flush()
        if self.stopping:
            return
        request_id = self.next_request_id()
        live = Live(
            kind,
            body,
            ids,
            asyncio.Queue(),
            caller_id=caller_id,
            elapsed_ms=elapsed_ms,
            remote_ttft_ms=remote_ttft_ms,
            admission=admission,
        )
        self.live[request_id] = live
        # Admitted as of now, before the engine counts the prompt's cached prefix.
        now_ms = self.now_ms()
        self.driver.arrive(
            request_id,
            len(ids),
            session_id=session_id,
            max_new_tokens=planning_limit(body),
            cached_tokens=self.engine.claim(request_id, ids),
            received_ms=received_ms,
            output_limit=output_limit(body),
            remote_ttft_ms=remote_ttft_ms,
            now_ms=now_ms,
        )
        # Leave the ids with Live so dispatch can release them while we wait.
        del ids
        try:
            while True:
                item = await live.queue.get()
                if item is None:
                    return
                yield item
        finally:
            self._client_gone(request_id)

    def _client_gone(self, request_id: str) -> None:
        """The client stopped reading: abort a stream still running, or take a
        waiting request out of the queue, and record either as cancelled. A finished
        request's entry stays until its boundary has recorded it."""
        live = self.live.get(request_id)
        if live is None:
            return
        if live.task is not None and not live.task.done():
            self._stop_stream(request_id, live)
            self.live.pop(request_id, None)
            if request_id in self.driver.requests:
                self.driver.cancel(request_id)
                self._record(request_id, live, ended="cancelled")
        elif (
            self.driver.requests.get(request_id) is not None
            and self.driver.requests[request_id].status == "waiting"
        ):
            self.live.pop(request_id, None)
            self.engine.release(request_id)
            self.driver.cancel(request_id)
            self._record(request_id, live, ended="cancelled")

    # Dispatches ------------------------------------------------------------------

    def _dispatch(self, request_id: str, route: Route) -> None:
        """Start the stream that serves a request the Router routed local
        (start_task), or decline one it routed remote."""
        if self.stopping:
            return
        entry = self.leases.get(request_id)
        if entry is not None:
            if not entry.routed.done():
                if route == "local":
                    state = self.driver.requests[request_id]
                    entry.dispatch_ms = state.dispatch_ms
                    entry.decision = self.driver.decision(request_id)
                    entry.cached_tokens_estimated = state.cached_tokens
                    entry.acquired = start_task(self._acquire_lease(request_id, entry))
                entry.routed.set_result(route)
            return
        live = self.live.get(request_id)
        if live is None:
            return
        if route == "local":
            # The stream can fail and settle inside start_task, before its
            # caller reads even the first frame.
            if live.admission is not None:
                live.admission.local = LocalAdmission(
                    request_id,
                    self.driver.decision(request_id),
                    self.driver.requests[request_id].cached_tokens,
                )
            live.task = start_task(self._stream_local(request_id, live))
            return
        live.queue.put_nowait(self._decline(request_id, live))
        live.queue.put_nowait(None)

    def _decline(self, request_id: str, live: Live | LeaseEntry) -> Declined:
        """End a remote request with no output and give its caller the reason
        and the time left to send it on."""
        self.engine.release(request_id)
        state = self.driver.requests[request_id]
        decision = "declined_" + self.driver.decision(request_id).removeprefix(
            "remote_"
        )
        request_log.info(
            "dispatch %s route=declined session=%r prompt_tokens=%d reason=%s",
            request_id,
            state.session_id,
            state.prompt_tokens,
            decision,
        )
        self.driver.remote_complete(request_id, 0)
        self._record(request_id, live, ended=decision)
        return Declined(request_id, decision, state.ttft_deadline_ms - self.now_ms())

    def _applied(self) -> None:
        # The pool follows the requests that may need connections, once everything
        # due now has been applied.
        if (
            not self.stopping
            and self.connections_handle is None
            and self.loop is not None
        ):
            self.connections_handle = self.loop.call_soon(self.keep_connections)

    def _settled(self, request_ids: list[str]) -> None:
        """Record the local requests that completed at a boundary, once its intents
        are applied."""
        for request_id in request_ids:
            live = self.live.get(request_id) or self.leases.get(request_id)
            if live is not None:
                self._record(request_id, live)

    def keep_connections(self) -> None:
        """Keep the engine's pool ready for the streams that may soon need a
        connection (Upstream.keep_ready), so that a burst of them, at arrivals
        that fall together, finds its connections open: one for each waiting
        request the engine has room to start."""
        self.connections_handle = None
        waiting = dispatched = residents = 0
        for request_id, state in self.driver.requests.items():
            if state.status == "waiting":
                waiting += request_id not in self.leases
            elif state.status == "dispatched":
                dispatched += 1
            elif state.status == "resident":
                residents += 1
        cap = self.profile.max_running_requests
        room = waiting if cap is None else max(0, cap - residents - dispatched)
        self.local.keep_ready(min(waiting, room))

    def _stop_stream(self, request_id: str, live: Live) -> None:
        """End the request's stream before it ends by itself, and abort what the
        engine runs of it, which a closed stream may not stop at once. The engine
        takes the abort before the request is released."""
        self.engine.abort(request_id)
        live.task.cancel()

    # Streams ----------------------------------------------------------------------

    def _session_headers(self, request_id: str) -> dict[str, str]:
        """The session id travels to the engine, so its cache can key on it."""
        session = self.driver.requests[request_id].session_id
        return {"X-Session-Id": session} if session else {}

    def _lose_caches(self) -> None:
        """The waiting requests whose cached prefixes shrank now plan with what they
        can still count on."""
        for request_id, cached in self.engine.lost():
            self.driver.cache_lost(request_id, cached)

    async def _acquire_lease(
        self, request_id: str, entry: LeaseEntry
    ) -> dict[str, Any]:
        fields = await self.engine.acquire(
            request_id,
            entry.ids,
            self._keeps_claim,
            prompt_tokens=entry.prompt_tokens,
        )
        entry.ids = ()
        self._lose_caches()
        return fields

    def _keeps_claim(self, request_id: str) -> bool:
        """Whether a claimed prefix should be the last to go: the router has sent
        its request already, or counts on it for a commitment."""
        state = self.driver.requests.get(request_id)
        return state is not None and (state.status != "waiting" or state.committed)

    async def _stream_local(self, request_id: str, live: Live) -> None:
        first = True
        try:
            # The engine's own fields, such as the slot the request runs in; a
            # waiting request whose claimed prefix the slot held plans its whole
            # prompt from now on.
            fields = await self.engine.acquire(request_id, live.ids, self._keeps_claim)
            self._lose_caches()
            path, body = self._local_request(live, fields)
            live.ids = ()
            stream = self.local.stream(
                path,
                body,
                self._session_headers(request_id),
                sent=live.mark_sent,
            )
            del body
            async for chunk in stream:
                self._relay(request_id, live, chunk)
                produced = tokens_in(chunk, len(live.token_ms))
                if produced:
                    first = False
                    live.token_ms = self.driver.tokens(
                        request_id, produced, observed_ms=chunk.arrived_ms
                    )
                if chunk.usage is not None:
                    live.usage = chunk.usage
        except asyncio.CancelledError:
            return
        except Exception as error:
            log.exception("local stream %s failed", request_id)
            self._fail(request_id, live, error)
            return
        finally:
            # A first token means the engine processed the whole prompt.
            self.engine.release(request_id, prefilled=not first)
        output = live.usage.completion_tokens if live.usage else len(live.token_ms)
        self.driver.complete(request_id, output)
        # Its boundary records it, once the Router has its completion.
        live.queue.put_nowait(DONE)
        live.queue.put_nowait(None)

    def _local_request(
        self, live: Live, fields: Mapping[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """The engine's endpoint for a request and the body it gets there. A chat
        request goes to the engine's chat endpoint with its conversation, so the
        engine splits the reply as the model writes it, and, where the engine
        takes them, with the ids the router rendered, so the engine runs the
        prompt the router counted and renders nothing again."""
        body = {
            "model": self.model,
            **{key: live.body[key] for key in FORWARDED if key in live.body},
            # A sim request runs exactly its limit.
            **({"ignore_eos": True} if live.body.get(SIM_FIELD) else {}),
            # The engine's completions default is 16 tokens, so the limit is
            # explicit: the client's, or the context the prompt leaves.
            "max_tokens": output_limit(live.body)
            or self.profile.context_tokens - len(live.ids),
            # The running output count with every chunk counts the tokens of a
            # chunk the engine merged, and of tokens its reply parser held back.
            "stream_options": {
                "include_usage": True,
                "continuous_usage_stats": True,
            },
            **fields,
        }
        if live.kind != "chat":
            return "/v1/completions", {**body, "prompt": live.json_ids()}
        chat = {key: live.body[key] for key in CHAT_FORWARDED if key in live.body}
        if self.formats and "response_format" in live.body:
            # A format the router let through, for the engine to hold the reply
            # to (unsupported_format).
            chat["response_format"] = live.body["response_format"]
        if self.engine.chat_ids_field is not None:
            chat[self.engine.chat_ids_field] = live.json_ids()
        return "/v1/chat/completions", {**body, **chat}

    def _relay(self, request_id: str, live: Live, chunk: Chunk) -> None:
        """Send a chunk on to the client as the engine wrote it: a chat reply's
        reasoning, answer, and tool calls come split by the engine's chat
        endpoint. A chat chunk goes under the router's id for the request and the
        model the client named, and without the running usage the router asked
        the engine for, which stays on the stream's last chunk alone."""
        if live.kind == "completions":
            live.queue.put_nowait(b"data: " + chunk.raw + b"\n\n")
            return
        payload = orjson.loads(chunk.raw)
        payload["id"] = request_id
        payload["model"] = live.body.get("model", self.model)
        if chunk.has_choice:
            payload.pop("usage", None)
        live.queue.put_nowait(b"data: " + orjson.dumps(payload) + b"\n\n")

    def _fail(self, request_id: str, live: Live, error: Exception) -> None:
        """End a request whose stream failed: send its client the error, and free
        and record it in the Router, which would otherwise wait on it forever."""
        payload = {"error": {"message": str(error), "type": type(error).__name__}}
        live.queue.put_nowait(b"data: " + orjson.dumps(payload) + b"\n\n")
        live.queue.put_nowait(None)
        if request_id in self.driver.requests:
            self.driver.cancel(request_id)
            self._record(request_id, live, ended="failed")

    # Engine checks -----------------------------------------------------------------

    def contract_problems(self, info: Mapping[str, Any]) -> list[str]:
        """What keeps the engine from serving: its contract problems."""
        return self.engine.problems(info)

    async def _poll_forever(self) -> None:
        """Check the engine's load snapshot against the router's state."""
        while True:
            await asyncio.sleep(self.poll_interval_s)
            try:
                load = await self.engine.load()
            except Exception:
                self.last_poll_ok = False
                log.warning("load snapshot failed", exc_info=True)
                continue
            if load is None:
                self.last_poll_ok = False
                continue
            self.check_load(*load)

    def check_load(self, running: int, waiting: int) -> None:
        """Compare one load snapshot with the router's residents and in-flight
        requests: warn once they have stayed apart for LOAD_POLLS polls in a row, and
        say when they agree again."""
        snapshot = self.driver.snapshot()
        expected = len(snapshot.residents) + len(snapshot.in_flight)
        self.last_poll_ok = True
        self.engine_running, self.engine_waiting = running, waiting
        self.router_expected = expected
        self.last_success_s = time.monotonic()
        if abs(running + waiting - expected) < self.LOAD_TOLERANCE:
            if self.load_apart >= self.LOAD_POLLS:
                log.info("the engine's load agrees with the router's count again")
            self.load_apart = 0
            return
        self.load_apart += 1
        if self.load_apart == self.LOAD_POLLS:
            log.warning(
                "the engine's load has disagreed with the router's count for %d "
                "polls in a row: the engine runs %d and queues %d requests; the "
                "router counts %d",
                self.LOAD_POLLS,
                running,
                waiting,
                expected,
            )

    # Telemetry -----------------------------------------------------------------

    def _record(
        self, request_id: str, live: Live | LeaseEntry, ended: str | None = None
    ) -> None:
        """Write the record of a request that has ended, from the summary the
        driver settles it with, which releases it."""
        summary = self.driver.settle(request_id, ended=ended)
        self.live.pop(request_id, None)
        self.leases.pop(request_id, None)
        record = Record(
            request_id=request_id,
            session_id=summary.session_id,
            policy=self.policy,
            route=summary.route,
            decision=summary.decision,
            arrival_ms=summary.arrival_ms,
            dispatch_ms=summary.dispatch_ms,
            sent_ms=live.sent_ms,
            first_token_ms=summary.first_token_ms,
            completion_ms=summary.completion_ms,
            prompt_tokens=summary.prompt_tokens,
            cached_tokens_estimated=summary.cached_tokens
            if summary.route == "local"
            else 0,
            cached_tokens_reported=live.cached_tokens_reported,
            output_tokens=summary.output_tokens,
            ttft_deadline_ms=summary.ttft_deadline_ms,
            cutoff_ms=summary.cutoff_ms,
            ttft_miss=summary.ttft_miss,
            tpot_miss=summary.tpot_miss,
            tpot_overrun_ms=summary.tpot_overrun_ms,
            caller_request_id=live.caller_id[:CALLER_ID_LENGTH]
            if live.caller_id
            else None,
            elapsed_ms=live.elapsed_ms,
            remote_ttft_ms=live.remote_ttft_ms,
            token_ms=list(live.token_ms),
        )
        try:
            self.telemetry.write(record)
        except OSError:
            log.exception("could not write telemetry for %s", request_id)


# The app -----------------------------------------------------------------------------


def create_app(service: Service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="nimbus router", lifespan=lifespan)

    def refused(problem: str | None) -> None:
        """Refuse, loudly, a request the engine's route cannot serve as asked."""
        if problem is not None:
            log.error("refused a request: %s", problem)
            raise HTTPException(400, problem)

    async def body_of(request: Request) -> dict[str, Any]:
        """The request's body, a JSON object, or a 400."""
        try:
            body = orjson.loads(await request.body())
        except orjson.JSONDecodeError:
            body = None
        if not isinstance(body, dict):
            raise HTTPException(400, "the body must be a JSON object")
        return body

    def session_of(header: str | None, body: Mapping[str, Any]) -> str | None:
        return header or body.get("session_id") or body.get("user")

    def milliseconds_of(request: Request, header: str) -> float | None:
        value = request.headers.get(header)
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            return math.nan

    def remote_ttft_of(request: Request, prompt_tokens: int) -> float | None:
        try:
            return service.remote_ttft(
                prompt_tokens,
                milliseconds_of(request, REMOTE_TTFT_HEADER),
                milliseconds_of(request, REMOTE_TTFT_FIXED_HEADER),
                milliseconds_of(request, REMOTE_TTFT_PER_TOKEN_HEADER),
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    def elapsed_of(request: Request) -> float | None:
        """How long the caller says it held the request before it sent it, in
        milliseconds."""
        elapsed_ms = milliseconds_of(request, ELAPSED_HEADER)
        if elapsed_ms is not None and not 0 <= elapsed_ms < math.inf:
            raise HTTPException(400, f"{ELAPSED_HEADER} must be milliseconds")
        return elapsed_ms

    def received_of(request: Request) -> float:
        """When the request's deadline counts from: now, or as long before now as
        its caller says it held the request."""
        return service.now_ms() - (elapsed_of(request) or 0.0)

    def caller_id_of(request: Request) -> str | None:
        """The caller's own id for the request, if it gives one."""
        value = request.headers.get(CALLER_ID_HEADER)
        return value[:CALLER_ID_LENGTH] if value else None

    async def watched(request: Request, response: Awaitable[Response]) -> Response:
        """A disconnect does not cancel the endpoint. Cancel its wait for the
        first chunk or a decline so the request ends at once."""
        handler = asyncio.current_task()
        waiting = True
        disconnected = False

        async def watch() -> None:
            nonlocal disconnected
            while (await request.receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            if waiting:
                handler.cancel()

        watcher = asyncio.create_task(watch())
        watcher.add_done_callback(
            lambda done: None if done.cancelled() else done.exception()
        )
        try:
            return await response
        except asyncio.CancelledError:
            if disconnected and not handler.uncancel():
                return Response(status_code=499)
            raise
        finally:
            waiting = False
            watcher.cancel()

    class _StreamResponse(StreamingResponse):
        def __init__(
            self,
            stream: AsyncIterator[bytes | Declined],
            first: bytes | None,
            headers: Mapping[str, str],
        ) -> None:
            self._stream = stream

            async def rest() -> AsyncIterator[bytes]:
                if first is not None:
                    yield first
                async for item in stream:
                    yield item

            super().__init__(rest(), media_type="text/event-stream", headers=headers)

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                await self.body_iterator.aclose()
                await self._stream.aclose()

    async def respond(
        stream: AsyncIterator[bytes | Declined], box: AdmissionBox
    ) -> Response:
        """Wait for the first chunk so a decline gets a status of its own."""
        try:
            first = await anext(stream, None)
        except BaseException:
            await stream.aclose()
            raise
        if isinstance(first, Declined):
            await stream.aclose()
            return JSONResponse(first.body(), status_code=DECLINED_STATUS)
        if first is None and box.local is None:
            await stream.aclose()
            return JSONResponse(
                {
                    "error": {
                        "message": "the router is stopping",
                        "type": "ServiceUnavailable",
                    }
                },
                status_code=503,
            )

        headers = {}
        if (admission := box.local) is not None:
            headers = {
                "X-Nimbus-Local-Request-Id": admission.request_id,
                "X-Nimbus-Decision": admission.decision,
                "X-Nimbus-Cached-Tokens-Estimated": str(
                    admission.cached_tokens_estimated
                ),
            }
        return _StreamResponse(stream, first, headers)

    def stream_response(
        request: Request,
        kind: str,
        body: dict[str, Any],
        ids: Sequence[int],
        session_id: str | None,
        received_ms: float,
    ) -> Awaitable[Response]:
        """Hand the ids to submit before the handler waits for the first token."""
        refused(
            over_context(len(ids), output_limit(body), service.profile.model_context)
        )
        refused(sim_problem(body))
        box = AdmissionBox()
        stream = service.submit(
            kind,
            body,
            ids,
            session_of(session_id, body),
            received_ms,
            remote_ttft_of(request, len(ids)),
            caller_id_of(request),
            elapsed_of(request),
            admission=box,
        )
        return watched(request, respond(stream, box))

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request, x_session_id: str | None = Header(default=None)
    ) -> Response:
        received_ms = received_of(request)
        body = await body_of(request)
        if not body.get("stream", False):
            raise HTTPException(400, "this router serves streaming requests only")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(400, "messages must be a nonempty list")
        if service.tokenizer is None:
            raise HTTPException(500, "no tokenizer loaded")
        refused(unsupported(body, service.formats))
        try:
            ids = await service.tokenize_chat(body)
        except (TypeError, ValueError) as error:
            raise HTTPException(400, str(error)) from error
        response = stream_response(
            request, "chat", body, ids, x_session_id, received_ms
        )
        del ids
        return await response

    @app.post("/v1/completions")
    async def completions(
        request: Request, x_session_id: str | None = Header(default=None)
    ) -> Response:
        received_ms = received_of(request)
        body = await body_of(request)
        if not body.get("stream", False):
            raise HTTPException(400, "this router serves streaming requests only")
        refused(unsupported_format(body))
        prompt = body.pop("prompt", None)
        ids: Sequence[int]
        if (
            isinstance(prompt, list)
            and all(isinstance(t, int) for t in prompt)
            and prompt
        ):
            ids = prompt
        elif isinstance(prompt, str) and service.tokenizer is not None:
            ids = await asyncio.get_running_loop().run_in_executor(
                None, service.tokenizer.text_ids, prompt
            )
        else:
            raise HTTPException(
                400, "prompt must be a nonempty list of token ids or a string"
            )
        response = stream_response(
            request, "completions", body, ids, x_session_id, received_ms
        )
        del prompt, ids
        return await response

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @app.get("/router/state")
    async def state() -> JSONResponse:
        snapshot = service.driver.snapshot()
        return JSONResponse(
            {
                "now_ms": snapshot.now_ms,
                "residents": len(snapshot.residents),
                "in_flight": len(snapshot.in_flight),
                "waiting": len(snapshot.waiting),
                "kv_reserved": snapshot.kv_reserved,
                "kv_capacity": snapshot.kv_capacity,
                "context_tokens": service.profile.context_tokens,
                "model_context_tokens": service.profile.model_context,
                "model": service.model,
                "completed": service.driver.completed,
                "engine": service.engine.name,
                "policy": service.policy,
                "max_running_requests": service.profile.max_running_requests,
                "kv_in_use": snapshot.kv_in_use,
                "committed_waiting": sum(1 for r in snapshot.waiting if r.committed),
                "slo": asdict(service.profile.slo),
                "provider_margin_ms": service.profile.provider.margin_ms,
                "capabilities": {
                    "flush": service.engine.can_flush,
                    **({"leases": True} if service.lease_server else {}),
                },
                **({"leases": len(service.leases)} if service.lease_server else {}),
                "cache_mirror": service.engine.cache_state(),
                "engine_sync": {
                    "enabled": service.poll_interval_s > 0
                    and service.engine.can_poll_load,
                    "load_apart": service.load_apart,
                    "last_poll_ok": service.last_poll_ok,
                    "engine_running": service.engine_running,
                    "engine_waiting": service.engine_waiting,
                    "router_expected": service.router_expected,
                    "last_success_age_ms": None
                    if service.last_success_s is None
                    else round(
                        (time.monotonic() - service.last_success_s) * 1_000.0, 1
                    ),
                },
                "json_formats": service.formats,
            }
        )

    @app.post("/router/flush")
    async def flush() -> JSONResponse:
        """Empty the engine's cache and the router's mirror of it, while the router
        holds no request, so the next requests find nothing cached."""
        if service.flush_task is not None:
            return JSONResponse(
                {"flushed": False, "reason": "a cache flush is in progress"},
                status_code=409,
            )
        held = len(service.live) + len(service.leases)
        if held:
            reason = f"the router holds {held} requests"
            return JSONResponse({"flushed": False, "reason": reason}, status_code=409)
        service.flush_done.clear()

        def finished(task: asyncio.Task) -> None:
            service.flush_task = None
            service.flush_done.set()
            if not task.cancelled():
                task.exception()

        async def run_flush() -> bool:
            async with asyncio.timeout(service.flush_timeout_s):
                return await service.engine.flush()

        service.flush_task = asyncio.create_task(run_flush())
        service.flush_task.add_done_callback(finished)
        try:
            flushed = await asyncio.shield(service.flush_task)
        except NotImplementedError as error:
            return JSONResponse(
                {"flushed": False, "reason": str(error)}, status_code=501
            )
        except TimeoutError:
            reason = (
                f"timed out waiting for the {service.engine.name} engine to flush "
                "its cache"
            )
            return JSONResponse({"flushed": False, "reason": reason}, status_code=504)
        except (httpx.HTTPError, OSError) as error:
            return JSONResponse(
                {"flushed": False, "reason": str(error)}, status_code=502
            )
        except asyncio.CancelledError:
            if service.stopping:
                return JSONResponse(
                    {"flushed": False, "reason": "the router is stopping"},
                    status_code=503,
                )
            raise
        if not flushed:
            reason = f"the {service.engine.name} engine refused to flush its cache"
            return JSONResponse({"flushed": False, "reason": reason}, status_code=502)
        return JSONResponse({"flushed": True})

    return app
