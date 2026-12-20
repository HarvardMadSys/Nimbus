"""The engines the router fronts: what each reports about its limits and load, the
settings its contract requires, and how much of a prompt it holds in its cache.

The base class knows nothing engine-specific: it reads no limits, checks no
settings, reports no load, holds nothing cached, cannot flush, and leaves an abort
to the closed stream. SGLang reads its configuration and load from its own
endpoints, mirrors its cache from the events it publishes when launched with
`--kv-events-config`, counting a hybrid model's reuse only where the engine saved a
recurrent state, and flushes and aborts through its own endpoints; the parts of
it that do no HTTP, its settings read back, its contract checks, the mirror, and
the subscriber to its events, are the library's (llm_nimbus/engines/). llama.cpp's
llama-server reports its slots and their context, the router
measures the rest at startup, and the router puts each local request in a slot of
its choosing, so it knows what every slot holds, and flushes by overwriting them.
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import accumulate
from typing import Any

import httpx
import numpy as np
import orjson

from llm_nimbus.engines import sglang as sglang_parts
from llm_nimbus.engines.sglang import prefix_hashes
from llm_nimbus.engines.sglang_events import CacheEvents
from llm_nimbus.profile import Profile
from llm_nimbus.server.tokenizer import described
from llm_nimbus.server.upstream import Upstream, UpstreamError, sse_lines

log = logging.getLogger("nimbus")


class Engine:
    """An engine with no endpoints beyond the OpenAI-compatible API, reached through
    the local upstream."""

    name = "generic"
    can_flush: bool = False
    can_poll_load: bool = False
    # The field of a chat request in which the engine's chat endpoint takes the
    # prompt's token ids, to run them as given instead of rendering and tokenizing
    # the messages again; None where it only takes the messages.
    chat_ids_field: str | None = None
    # Whether calibration measures a decode step at each resident count and the
    # step model reads it off those points (StepModel.decode_rows_ms), where a
    # line in the count, the default, does not hold.
    decode_by_rows = False

    def __init__(self, upstream: Upstream) -> None:
        self.upstream = upstream
        # Called, where the engine learns of lost caches as they happen rather
        # than at a dispatch, once lost() has some to report.
        self.on_lost: Callable[[], None] | None = None

    def rendered_tools(self, tools: Sequence[Any] | None) -> list[Any] | None:
        """A chat request's tools as the engine's chat endpoint hands them to the
        template, so the router renders the prompt the engine would."""
        return None if tools is None else [described(tool) for tool in tools]

    async def info(self) -> dict[str, Any]:
        """The engine's configuration, from its own endpoint."""
        return {}

    def read_back(self, info: Mapping[str, Any], profile: Profile) -> Profile:
        """The profile with the limits the engine actually has."""
        return profile

    def problems(self, info: Mapping[str, Any]) -> list[str]:
        """Settings that break the contract, so the router refuses to serve."""
        return []

    def formats_replies(self, info: Mapping[str, Any]) -> bool:
        """Whether the engine's chat endpoint holds a reply to the JSON a
        response_format asks for, so the router passes the format on rather than
        refuse a request that carries one."""
        return False

    def warnings(self, info: Mapping[str, Any], profile: Profile) -> list[str]:
        """Settings that cost accuracy or reuse rather than break the contract."""
        return []

    async def load(self) -> tuple[int, int] | None:
        """The engine's running and waiting requests, where it reports them."""
        return None

    def cache_state(self) -> dict[str, Any]:
        """What the router knows of the cache without asking the engine."""
        return {"kind": "none"}

    async def flush(self) -> bool:
        """Empty the engine's cache and the mirror of it, which the router asks for
        only while it holds no request; False if the engine refused."""
        raise NotImplementedError(f"the {self.name} engine cannot flush its cache")

    async def describe(self, info: Mapping[str, Any]) -> dict[str, Any]:
        """The engine's release, settings, and accelerator, which a calibrated
        profile records."""
        return {}

    async def start(self, info: Mapping[str, Any]) -> None:
        """Begin following the engine's cache."""

    async def stop(self) -> None:
        """Stop following the engine's cache, once the aborts sent have reached it."""

    def cached_prefix(self, ids: Sequence[int]) -> int:
        """How many of a prompt's leading tokens the engine holds, which its prefill
        reuses instead of computing."""
        return 0

    # A request's life on the engine: the server claims what it will reuse when
    # the request arrives, acquires a place for it when it is sent locally, aborts
    # it if the router stops its stream early, and releases it when its stream ends
    # or it leaves without one.

    def claim(self, request_id: str, ids: Sequence[int]) -> int:
        """The prompt's cached prefix at arrival, kept for the request where the
        engine can hold it until the request is sent."""
        return self.cached_prefix(ids)

    async def acquire(
        self,
        request_id: str,
        ids: Sequence[int],
        keep: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        """Fields the local request needs, once the engine has room for it. Where
        that room holds a prefix another request claimed, a claim keep accepts
        goes last."""
        return {}

    def lost(self) -> list[tuple[str, int]]:
        """The waiting requests whose claimed prefixes shrank since the last call,
        each with the prefix it can still count on: one that went to another
        request, or that the engine evicted."""
        return []

    def abort(self, request_id: str) -> None:
        """The router is closing the request's stream before it ends: stop what the
        engine runs of it, where a closed stream would leave it running for a while,
        and nothing for a request the engine does not hold. It comes before the
        request's release."""

    def release(self, request_id: str, prefilled: bool = False) -> None:
        """The request is done with the engine, or never reached it; prefilled says
        whether the engine processed its whole prompt."""


class Sglang(CacheEvents, Engine):
    """SGLang: `/server_info` for the configuration, `/v1/loads` for the load, the
    cache events it publishes, mirrored page by page by the library's CacheEvents,
    and `/abort_request` to stop a request by the id the router sent it with."""

    name = "sglang"
    can_flush: bool = True
    can_poll_load: bool = True
    chat_ids_field = "input_ids"
    # The fields of a tool's function its chat endpoint knows: it drops any other,
    # renders the first three as null where the client left them out, and leaves
    # out an option that is null.
    TOOL_FIELDS = ("description", "name", "parameters")
    TOOL_OPTIONS = ("strict", "defer_loading")
    # The settings a calibrated step model depends on, recorded in its provenance.
    SETTINGS = (
        "version",
        "model_path",
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "attention_backend",
        "page_size",
        "chunked_prefill_size",
        "enable_mixed_chunk",
        "disable_overlap_schedule",
        "max_prefill_tokens",
        "max_running_requests",
        "max_total_num_tokens",
        "mem_fraction_static",
        "enable_hierarchical_cache",
    )
    # This many local requests prefilled with no cache event received means the
    # events are not reaching the router.
    SILENT_AFTER = 4

    def __init__(
        self, upstream: Upstream, kv_events_endpoint: str | None = None
    ) -> None:
        Engine.__init__(self, upstream)
        CacheEvents.__init__(self)
        self.kv_events_endpoint = kv_events_endpoint
        # The id each local request was sent with, and the aborts not yet through.
        self.rids: dict[str, str] = {}
        self.aborts: set[asyncio.Task] = set()

    def rendered_tools(self, tools: Sequence[Any] | None) -> list[Any] | None:
        """The tools as SGLang's chat endpoint hands them to the template, as of
        0.5.23: a tool's type, its function, and its defer_loading, null where it
        has none; the function's fields in the client's order, then those of its
        description, name, and parameters the client left out, as null, and none
        it does not know, nor a strict or defer_loading that is null. A function
        without a defer_loading of its own takes its tool's, which is how a
        template that hides deferred tools, as GLM's does, learns of it."""
        if tools is None:
            return None
        rendered = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict):
                rendered.append(tool)
                continue
            deferred = function.get("defer_loading")
            if deferred is None:
                deferred = tool.get("defer_loading")
            known = {}
            for key, value in function.items():
                if key == "defer_loading":
                    value = deferred
                if key in self.TOOL_FIELDS or (
                    key in self.TOOL_OPTIONS and value is not None
                ):
                    known[key] = value
            for key in self.TOOL_FIELDS:
                known.setdefault(key, None)
            if deferred is not None:
                known.setdefault("defer_loading", deferred)
            rendered.append(
                {
                    "type": tool.get("type", "function"),
                    "function": known,
                    "defer_loading": tool.get("defer_loading"),
                }
            )
        return rendered

    async def info(self) -> dict[str, Any]:
        response = await self.upstream.http.get("/server_info")
        response.raise_for_status()
        return response.json()

    def read_back(self, info: Mapping[str, Any], profile: Profile) -> Profile:
        return sglang_parts.read_back(info, profile)

    def problems(self, info: Mapping[str, Any]) -> list[str]:
        return sglang_parts.problems(info)

    def formats_replies(self, info: Mapping[str, Any]) -> bool:
        return sglang_parts.formats_replies(info)

    def warnings(self, info: Mapping[str, Any], profile: Profile) -> list[str]:
        return sglang_parts.warnings(info, profile)

    async def describe(self, info: Mapping[str, Any]) -> dict[str, Any]:
        response = await self.upstream.http.get("/v1/loads")
        response.raise_for_status()
        described = {key: info[key] for key in self.SETTINGS if key in info}
        described["accelerator"] = response.json().get("accelerator")
        return described

    async def load(self) -> tuple[int, int] | None:
        response = await self.upstream.http.get("/v1/loads")
        response.raise_for_status()
        loads = response.json().get("loads") or []
        if not loads:
            return None
        running = sum(int(x.get("num_running_reqs", 0)) for x in loads)
        waiting = sum(int(x.get("num_waiting_reqs", 0)) for x in loads)
        return running, waiting

    async def flush(self) -> bool:
        """Empty the cache with `/flush_cache`, which the engine refuses while it
        holds a request, and the mirror with it."""
        try:
            response = await self.upstream.http.post("/flush_cache")
        except (httpx.HTTPError, OSError, asyncio.CancelledError):
            self.clear()  # The engine may have flushed before its reply was lost.
            raise
        if response.status_code != 200:
            return False
        self.clear()
        return True

    # The cache ------------------------------------------------------------------

    async def start(self, info: Mapping[str, Any]) -> None:
        """Follow the cache events (CacheEvents.subscribe), on the engine's host
        or at the endpoint given."""
        await self.subscribe(
            info,
            self.upstream.http.base_url.host,
            endpoint=self.kv_events_endpoint,
        )

    async def stop(self) -> None:
        await self.unsubscribe()
        await asyncio.gather(*self.aborts, return_exceptions=True)

    # Requests -------------------------------------------------------------------

    async def acquire(
        self,
        request_id: str,
        ids: Sequence[int],
        keep: Callable[[str], bool] | None = None,
        *,
        prompt_tokens: int | None = None,
    ) -> dict[str, Any]:
        """The id to send the request with: its own id, a hyphen, and eight random
        hex digits, new with each dispatch, so a request sent again never reuses
        an id the engine may still hold. SGLang aborts every request whose id
        begins with the one given, and none of these begins with another: the
        suffix's length is fixed, and no request id continues another with a
        hyphen. The engine refreshes the recurrent state its prompt matches, the
        newest state point from now on, when the full prompt is known."""
        claim = self.unclaim(request_id)
        if self.states_only:
            length = claim.length if claim is not None else prompt_tokens
            if length is None or len(ids) == length:
                hashes = claim.hashes if claim is not None else prefix_hashes(ids)
                _, end = self.estimate(hashes, len(ids))
                if end is not None:
                    self.states.move_to_end(end)
        rid = f"{request_id}-{uuid.uuid4().hex[:8]}"
        self.rids[request_id] = rid
        return {"rid": rid}

    def abort(self, request_id: str) -> None:
        """Send the request's id to `/abort_request`, which drops it from the queue at
        once, or ends it at its next step if it prefills or runs. A closed stream
        alone stops a running request at once, but one still waiting for its first
        token, as a request the router aborts at its cutoff is, only at a check
        every few seconds or at its first token, once the engine has prefilled it."""
        rid = self.rids.get(request_id)
        if rid is None:
            return
        task = asyncio.create_task(self._abort(rid))
        self.aborts.add(task)
        task.add_done_callback(self.aborts.discard)

    async def _abort(self, rid: str) -> None:
        # A burst of cutoffs aborts many requests at once: each goes on a connection
        # the pool keeps ready, as a stream does, where httpx would open its own.
        try:
            await self.upstream.post("/abort_request", {"rid": rid})
        except (httpx.HTTPError, UpstreamError, OSError) as error:
            log.warning("could not abort %s in the engine: %r", rid, error)

    def release(self, request_id: str, prefilled: bool = False) -> None:
        """Forget the request; once enough local requests have prefilled with no
        cache event arriving, say the events are not reaching the router."""
        self.rids.pop(request_id, None)
        self.unclaim(request_id)
        if not prefilled:
            return
        self.prefilled += 1
        if (
            self.task is not None
            and not self.batches
            and self.prefilled >= self.SILENT_AFTER
            and not self.silent_logged
        ):
            self.silent_logged = True
            log.error(
                "cache events: none has arrived though the engine prefilled %d "
                "requests, so plans assume nothing is cached; check that the "
                "engine's --kv-events-config publishes where the router listens",
                self.prefilled,
            )


NO_TOKENS = np.zeros(0, dtype=np.int64)


def common_prefix(a: np.ndarray, b: np.ndarray) -> int:
    """How many leading tokens two token arrays share."""
    n = min(len(a), len(b))
    mismatch = np.flatnonzero(a[:n] != b[:n])
    return int(mismatch[0]) if mismatch.size else n


def lone_passes(length: int, n_batch: int, splits: Sequence[int]) -> list[int]:
    """The prompt tokens each pass takes of a prompt alone on an idle engine: up to
    the batch size, and never past a point where the engine splits off its last
    tokens, given as counts of tokens left."""
    passes = []
    left = length
    while left:
        piece = left - max((s for s in splits if s < left), default=0)
        passes.append(min(piece, n_batch))
        left -= passes[-1]
    return passes


@dataclass(slots=True)
class Slot:
    """One of llama-server's slots as the router knows it: the last prompt it ran,
    which a request sent to it reuses up to their common prefix, the positions of
    the context checkpoints it holds, oldest first, the count of releases when it
    last finished,
    the request running in it, and the waiting request whose cached prefix it
    holds."""

    tokens: np.ndarray = field(default_factory=lambda: NO_TOKENS)
    checkpoints: list[int] = field(default_factory=list)
    released: int = 0
    running: str | None = None
    claimed: str | None = None


class LlamaCpp(Engine):
    """llama.cpp's llama-server: `/props` for its slots and their context, `/slots`
    for the load, and a probe at startup for what it does not report.

    The router puts each local request in a slot of its choosing with `id_slot`. A
    slot keeps the last prompt it ran, and a request sent to it reuses their common
    prefix, so the router mirrors each slot's prompt. The mirror leaves out what
    the slot generated, which the stream does not carry: a later turn reuses it
    only where the chat template renders the reply back token for token.

    A sliding-window or recurrent model can resume a prompt only where the engine
    still holds that layer state. The engine recycles a sliding window's older
    cells once its cache wraps, so for such models it saves context checkpoints,
    splitting each prompt's last tokens into passes of their own to do so: it
    saves one where each of a prompt's last two passes begins, the second 4 tokens
    before the prompt's end. A prompt that does not continue a slot's whole
    content resumes from the newest checkpoint whose state lies within the common
    prefix, a token short of the checkpoint, whose last token the engine computes
    again. When the probe finds those splits, the mirror counts reuse from
    checkpoints alone, assuming every prompt resumes from one, which never counts
    more than the engine reuses.
    """

    name = "llama.cpp"
    # A decode step is no line in its rows here: the CUDA backend multiplies up to
    # 8 rows by matrix-vector kernels and more by batched ones (MMVQ_MAX_BATCH_SIZE
    # in ggml-cuda/mmvq.cuh, and fewer rows for a mixture-of-experts model's
    # expert layers), whose cost per row falls as rows are added. A pass that also
    # prefills always batches, so the mixed decode cost stays a line.
    decode_by_rows = True
    can_flush: bool = True
    can_poll_load: bool = True
    # A request claims an idle slot whose prompt holds more than this share of its
    # own, the threshold llama-server applies when it picks a slot itself, and at
    # least KEEP of whose prompt it continues, as a session's next turn does: a
    # prompt that shares only a system prompt with a slot leaves it to its session.
    SIMILARITY = 0.10
    KEEP = 0.5
    # The probe measures the batch size with a prompt at most this long.
    PROBE_TOKENS = 32_768
    # The most checkpoints a slot keeps, and the spacing it thins its older ones to
    # before dropping the oldest, llama-server's defaults (--ctx-checkpoints,
    # --checkpoint-min-step).
    CHECKPOINTS = 32
    CHECKPOINT_MIN_STEP = 8_192
    # The settings a calibrated step model depends on, recorded in its provenance.
    SETTINGS = (
        "build_info",
        "model_path",
        "model_ftype",
        "total_slots",
        "n_ctx",
        "n_batch",
    )

    def __init__(self, upstream: Upstream) -> None:
        super().__init__(upstream)
        self.slots: list[Slot] = []
        # Where the engine splits off a prompt's last tokens, as counts of tokens
        # left, which the probe measures; none for a model without checkpoints.
        self.splits: tuple[int, ...] = ()
        # Waiting requests and the slots they claimed; local requests with their
        # slots, prompts, and the prefix their slot shared with them; requests sent
        # locally while every slot runs; claimants whose slots went to others, until
        # lost() reports them.
        self.claims: dict[str, int] = {}
        self.running: dict[str, tuple[int, np.ndarray, int]] = {}
        self.waiting: deque[tuple[str, asyncio.Future]] = deque()
        self.taken: list[str] = []
        self.releases = 0
        self.rng = random.Random()
        self.vocab = 32_000

    # Configuration --------------------------------------------------------------

    async def info(self) -> dict[str, Any]:
        """The slots and their context from `/props`, then the probe; the mirror
        starts with every slot empty."""
        response = await self.upstream.http.get("/props")
        response.raise_for_status()
        props = response.json()
        info: dict[str, Any] = {
            "build_info": props.get("build_info"),
            "model_path": props.get("model_path"),
            "model_ftype": props.get("model_ftype"),
            "total_slots": int(props["total_slots"]),
            "n_ctx": int(props["default_generation_settings"]["n_ctx"]),
        }
        info.update(await self.probe(info))
        self.splits = tuple(info["splits"])
        self.slots = [Slot() for _ in range(info["total_slots"])]
        self.claims, self.running, self.waiting, self.taken = {}, {}, deque(), []
        return info

    async def probe(self, info: Mapping[str, Any]) -> dict[str, Any]:
        """What llama-server does not report, from requests of random tokens on an
        idle engine:

        - the batch size: the prompt tokens the first pass of a long prompt takes,
          or only a lower bound when it took the whole prompt and a slot would
          hold a longer one;
        - the split points: a prompt a batch and a half long takes full batches
          except where the engine ends a pass early to split off its last tokens,
          as it does to save context checkpoints;
        - retention: after another slot runs a request, a slot must reuse the
          whole of its last prompt.
        """
        http = self.upstream.http
        response = await http.get("/v1/models")
        response.raise_for_status()
        meta = (response.json().get("data") or [{}])[0].get("meta") or {}
        self.vocab = int(meta.get("n_vocab") or 32_000)
        context = info["n_ctx"]

        long = min(context - 16, self.PROBE_TOKENS)
        first, _ = await probe_request(http, 0, self.random_ids(long), passes=1)
        n_batch = first[0]
        length = max(1, min(n_batch + n_batch // 2, context - 32))
        prompt = self.random_ids(length)
        passes, _ = await probe_request(http, 0, prompt)
        # A pass short of the batch size before the end stopped where the engine
        # splits the prompt.
        ends = list(accumulate(passes))[:-1]
        splits = sorted(
            (length - end for end, size in zip(ends, passes) if size < n_batch),
            reverse=True,
        )
        if info["total_slots"] > 1:
            await probe_request(http, 1, self.random_ids(16))
        _, reused = await probe_request(http, 0, prompt + self.random_ids(16))
        return {
            "n_batch": n_batch,
            # A first pass that took a prompt shorter than a slot allows whole only
            # bounds the batch size.
            "n_batch_at_least": n_batch == long < context - 16,
            "splits": splits,
            "probe_passes": passes,
            "probe_reused": [reused, length],
        }

    def random_ids(self, n: int) -> list[int]:
        """n random token ids from the vocabulary's ordinary range, which no prompt
        shares."""
        return [self.rng.randrange(1_000, min(self.vocab, 30_000)) for _ in range(n)]

    def read_back(self, info: Mapping[str, Any], profile: Profile) -> Profile:
        """The running cap and the context of a slot, a pool of every slot's
        context, and the measured batch size and split points; llama-server mixes
        decodes into every pass, takes whatever room a pass has left, token by
        token rather than in pages, and fills it in slot order, and it forms each
        pass as it sends the last one's tokens, one step ahead of the router. A
        pool or context smaller than the profile's is taken as is."""
        changes: dict[str, Any] = {
            "max_running_requests": info["total_slots"],
            "chunk_size_tokens": info["n_batch"],
            "mixed_batches": True,
            "min_chunk_tokens": 1,
            "page_size": 1,
            "slot_order": True,
            "tail_tokens": tuple(info["splits"]),
            "steps_ahead": 1,
        }
        context = info["n_ctx"]
        if context < profile.context_tokens:
            changes["context_tokens"] = context
        pool = info["total_slots"] * context
        if pool < profile.kv_capacity_tokens:
            changes["kv_capacity_tokens"] = pool
        return replace(profile, **changes)

    def problems(self, info: Mapping[str, Any]) -> list[str]:
        """The probe's passes must be the ones the router plans, and a slot must keep
        its prompt."""
        problems = []
        length = info["probe_reused"][1]
        expected = lone_passes(length, info["n_batch"], info["splits"])
        if info["probe_passes"] != expected:
            problems.append(
                f"a {length}-token prompt took passes of {info['probe_passes']} "
                f"tokens, not the {expected} the batch size and split points give"
            )
        reused, sent = info["probe_reused"]
        if reused != sent:
            problems.append(
                f"a slot reused {reused} of the {sent} tokens of its last prompt once "
                "another slot had run a request; run llama-server with --cache-ram 0 "
                "and prompt caching on, so each slot keeps its prompt"
            )
        return problems

    def warnings(self, info: Mapping[str, Any], profile: Profile) -> list[str]:
        """A batch size the probe could only bound from below."""
        if not info.get("n_batch_at_least"):
            return []
        warning = (
            f"the first pass took the probe's whole {info['n_batch']}-token prompt, "
            "so the router plans passes of that size where the engine may run larger"
        )
        return [warning]

    async def describe(self, info: Mapping[str, Any]) -> dict[str, Any]:
        return {key: info[key] for key in self.SETTINGS if key in info}

    async def load(self) -> tuple[int, int] | None:
        """The slots processing a request, and the requests sent locally that wait
        here for a slot."""
        response = await self.upstream.http.get("/slots")
        response.raise_for_status()
        running = sum(bool(s.get("is_processing")) for s in response.json())
        return running, len(self.waiting)

    def cache_state(self) -> dict[str, Any]:
        """How many slots run a request, and how many hold a prompt."""
        return {
            "kind": "slots",
            "total_slots": len(self.slots),
            "busy_slots": sum(1 for s in self.slots if s.running is not None),
            "warm_slots": sum(1 for s in self.slots if len(s.tokens) > 0),
        }

    async def flush(self) -> bool:
        """Overwrite every slot's prompt with a few random tokens, which no request
        shares, and start the mirror over with every slot empty, as after the
        startup probe; False while a slot runs a request or one waits for a slot."""
        if self.running or self.waiting:
            return False
        self.slots = [Slot() for _ in self.slots]
        self.claims, self.taken = {}, []
        for index in range(len(self.slots)):
            await probe_request(self.upstream.http, index, self.random_ids(16))
        return True

    # Slots ----------------------------------------------------------------------

    def resume(self, slot: Slot, shared: int) -> int:
        """The checkpoint a prompt sharing shared tokens with the slot resumes from:
        the newest whose state lies within the shared prefix, as the engine
        searches them, or 0 for none."""
        return next((c for c in reversed(slot.checkpoints) if c - 1 <= shared), 0)

    def reused(self, slot: Slot, shared: int, length: int) -> int:
        """The prefix a prompt of length tokens sharing shared with the slot's
        prompt reuses there: the common prefix, short of the last token, which a
        prefill always computes; or, on an engine that saves checkpoints, the
        checkpoint it resumes from, short of the checkpoint's last token."""
        if not self.splits:
            return max(0, min(shared, length - 1))
        return max(0, min(self.resume(slot, shared) - 1, length - 1))

    def home(self, tokens: np.ndarray) -> tuple[int | None, int]:
        """The idle, unclaimed slot where the prompt reuses the most, past both
        thresholds, and what it reuses there."""
        best, held = None, 0
        for index, slot in enumerate(self.slots):
            if slot.running is not None or slot.claimed is not None:
                continue
            shared = common_prefix(slot.tokens, tokens)
            if shared <= self.SIMILARITY * len(tokens) or shared < self.KEEP * len(
                slot.tokens
            ):
                continue
            reused = self.reused(slot, shared, len(tokens))
            if reused > held:
                best, held = index, reused
        return best, held

    def cached_prefix(self, ids: Sequence[int]) -> int:
        return self.home(np.asarray(ids, dtype=np.int64))[1]

    def claim(self, request_id: str, ids: Sequence[int]) -> int:
        """The prefix the request's home slot holds, which no other request is
        given while it waits, unless every idle slot is someone's home."""
        index, held = self.home(np.asarray(ids, dtype=np.int64))
        if index is not None:
            self.slots[index].claimed = request_id
            self.claims[request_id] = index
        return held

    async def acquire(
        self,
        request_id: str,
        ids: Sequence[int],
        keep: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        """Pin the request to its home slot, or else to an empty slot, then to the
        one least recently released: unclaimed before claimed, and of claimed
        ones, those whose claimants keep declines first, each claimant whose slot
        goes reported by lost(); with every slot running, wait for the first
        released."""
        index = self.claims.pop(request_id, None)
        if index is None:
            idle = [i for i, s in enumerate(self.slots) if s.running is None]
            if idle:

                def order(i: int) -> tuple[bool, bool, bool, int]:
                    claimant = self.slots[i].claimed
                    return (
                        claimant is not None,
                        claimant is not None and keep is not None and keep(claimant),
                        len(self.slots[i].tokens) > 0,
                        self.slots[i].released,
                    )

                index = min(idle, key=order)
                victim = self.slots[index].claimed
                if victim is not None:
                    # The claimant's cached prefix, counted at its arrival, is gone:
                    # every idle slot is claimed, so it has no other.
                    log.info(
                        "slot %d goes to %s, so %s loses the prefix it claimed there",
                        index,
                        request_id,
                        victim,
                    )
                    self.claims.pop(victim, None)
                    self.taken.append(victim)
            else:
                index = await self._wait(request_id)
        slot = self.slots[index]
        slot.running, slot.claimed = request_id, None
        tokens = np.asarray(ids, dtype=np.int64)
        self.running[request_id] = (index, tokens, common_prefix(slot.tokens, tokens))
        return {"id_slot": index, "cache_prompt": True, "timings_per_token": True}

    def lost(self) -> list[tuple[str, int]]:
        """A claimant whose slot went to another request computes its whole
        prompt."""
        taken, self.taken = self.taken, []
        return [(request_id, 0) for request_id in taken]

    async def _wait(self, request_id: str) -> int:
        """The slot release hands this request, in the order the requests came."""
        future = asyncio.get_running_loop().create_future()
        entry = (request_id, future)
        self.waiting.append(entry)
        try:
            return await future
        except asyncio.CancelledError:
            if entry in self.waiting:
                self.waiting.remove(entry)
            elif future.done() and not future.cancelled():
                # A slot was handed over, but the request left before it ran.
                self._free(future.result(), NO_TOKENS, [])
            raise

    def release(self, request_id: str, prefilled: bool = False) -> None:
        """Drop the request's claim, and free its slot. If the engine processed the
        whole prompt, the slot holds it, keeps the checkpoints up to the one the
        prompt resumed from and within the prefix it shared, and saves one where
        each of the prompt's last two passes began, keeping as many as the engine
        does (saved); otherwise it holds nothing the router can count on."""
        index = self.claims.pop(request_id, None)
        if index is not None and self.slots[index].claimed == request_id:
            self.slots[index].claimed = None
        entry = self.running.pop(request_id, None)
        if entry is None:
            return
        index, tokens, shared = entry
        if not prefilled:
            self._free(index, NO_TOKENS, [])
            return
        slot, checkpoints = self.slots[index], []
        if self.splits:
            bound = min(self.resume(slot, shared), shared)
            held = [(c, False) for c in slot.checkpoints if c <= bound]
            start = self.reused(slot, shared, len(tokens))
            for split in self.splits:
                # A pass begins at the split, or where the prompt resumed if later.
                at = max(start, len(tokens) - split)
                if 0 < at < len(tokens):
                    held = self.saved(held, at)
            checkpoints = [c for c, _ in held]
        self._free(index, tokens, checkpoints)

    def saved(self, held: list[tuple[int, bool]], at: int) -> list[tuple[int, bool]]:
        """A slot's checkpoints, oldest first, as (position, saved for the request
        now running), once the engine saves one at position at. While the slot
        holds all but one of its checkpoints or more, the engine drops, oldest
        first, each one an earlier request saved within the minimum step of the
        one kept before it; then the oldest while the slot is full; and it
        replaces one at the same position."""
        held, last, k = list(held), None, 0
        while k < len(held) and len(held) + 1 >= self.CHECKPOINTS:
            position, current = held[k]
            if (
                not current
                and last is not None
                and position <= last + self.CHECKPOINT_MIN_STEP
            ):
                del held[k]
                continue
            last, k = position, k + 1
        del held[: max(0, len(held) - self.CHECKPOINTS + 1)]
        return [(c, mine) for c, mine in held if c != at] + [(at, True)]

    def _free(self, index: int, tokens: np.ndarray, checkpoints: list[int]) -> None:
        self.releases += 1
        slot = self.slots[index]
        slot.tokens, slot.checkpoints = tokens, checkpoints
        slot.released, slot.running = self.releases, None
        while self.waiting:
            request_id, future = self.waiting.popleft()
            if not future.done():
                slot.running = request_id
                future.set_result(index)
                return


async def probe_request(
    http: httpx.AsyncClient,
    slot: int,
    ids: list[int],
    *,
    passes: int | None = None,
) -> tuple[list[int], int]:
    """One request for one token in a slot: the prompt tokens each of its passes
    processed, from its progress events, and the cached tokens its usage reports.
    With passes, it closes the stream, which aborts the request, after that many."""
    body = {
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "id_slot": slot,
        "cache_prompt": True,
        "return_progress": True,
        "stream": True,
    }
    sizes: list[int] = []
    processed: int | None = None
    cached = 0
    async with http.stream("POST", "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in sse_lines(response):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            payload = orjson.loads(data)
            if "error" in payload:
                raise RuntimeError(f"the engine failed a probe: {payload['error']}")
            progress = payload.get("prompt_progress")
            if progress is not None:
                now = int(progress["processed"])
                if processed is not None and now > processed:
                    sizes.append(now - processed)
                    if passes is not None and len(sizes) >= passes:
                        break
                processed = now
            usage = payload.get("usage")
            if usage:
                details = usage.get("prompt_tokens_details") or {}
                cached = int(details.get("cached_tokens") or 0)
    return sizes, cached


ENGINES: dict[str, type[Engine]] = {
    "generic": Engine,
    "sglang": Sglang,
    "llama.cpp": LlamaCpp,
}
