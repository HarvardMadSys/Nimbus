"""The engines: a request's tools as each hands them to the template, SGLang's
contract check and warnings, read-back limits, and load, the
cache mirror, fed by events published over ZMQ in SGLang's format and emptied by a
flush the engine accepts, and the ids it sends requests with, which its aborts
name; llama.cpp's probe, read-back, and contract check, and
the slots the router puts its requests in, with the prompts and checkpoints it
mirrors there."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import gc
import json
import random
import time
import unittest
from typing import Any, ClassVar
from unittest import mock

import httpx
import msgspec
import zmq
import zmq.asyncio

from llm_nimbus.engines.sglang import HASH_SEED, extend_hash, prefix_hashes
from llm_nimbus.engines.sglang_events import (
    on_host,
    publisher_binds,
    uses_ipv6,
    valid_endpoint,
)
from llm_nimbus.server.engines import Engine, LlamaCpp, Sglang, Slot
from llm_nimbus.server.service import create_app
from llm_nimbus.server.upstream import Upstream
from tests.server.fixtures import (
    ENGINE_INFO,
    PROFILE,
    mock_client,
    service_for,
)
from tests.server.llama_server import FakeLlamaServer

# For the engines' methods that never reach the engine.
UPSTREAM = Upstream("http://engine")


def stored(page: int, parent: int | None, tokens: tuple) -> dict:
    """A stored page as SGLang publishes it, one page per event."""
    return {
        "type": "BlockStored",
        "block_hashes": [page],
        "parent_block_hash": parent,
        "token_ids": list(tokens),
        "block_size": len(tokens),
        "medium": "GPU",
    }


def removed(pages: list[int]) -> dict:
    return {"type": "BlockRemoved", "block_hashes": pages, "medium": "GPU"}


def run(first: int, parent: int | None, tokens: tuple) -> dict:
    """A run of pages of one token, first, first + 1, and so on, as SGLang publishes
    a node it inserts: one event, its pages chained, which ends at the node's
    recurrent state on a hybrid model."""
    return {
        "type": "BlockStored",
        "block_hashes": list(range(first, first + len(tokens))),
        "parent_block_hash": parent,
        "token_ids": list(tokens),
        "block_size": 1,
        "medium": "GPU",
    }


class RenderedTools(unittest.TestCase):
    FULL: ClassVar[dict[str, Any]] = {
        "name": "read_file",
        "description": "Read.",
        "parameters": {},
    }

    def test_a_tool_without_a_description_gets_an_empty_one(self) -> None:
        """GPT-OSS's template writes every tool's description."""
        rendered = Engine(UPSTREAM).rendered_tools(
            [
                {"type": "function", "function": self.FULL},
                {"type": "function", "function": {"name": "f"}},
            ]
        )
        self.assertEqual(rendered[0]["function"], self.FULL)
        self.assertEqual(rendered[1]["function"], {"name": "f", "description": ""})
        self.assertIsNone(Engine(UPSTREAM).rendered_tools(None))

    def test_sglang_renders_what_its_chat_endpoint_does(self) -> None:
        """Each tool as SGLang 0.5.23's own Tool model dumps it for the template,
        key for key and in its order: the client's order of a function's fields,
        a missing description, name, or parameters as null after them, no field
        it does not know and no null strict, the tool's defer_loading on a
        function that has none of its own, and the tool's own, null without one."""
        cases = [
            (
                {"type": "function", "function": self.FULL},
                {"type": "function", "function": self.FULL, "defer_loading": None},
            ),
            (
                {
                    "type": "function",
                    "function": {"name": "ls", "parameters": {"type": "object"}},
                    "defer_loading": True,
                },
                {
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "parameters": {"type": "object"},
                        "description": None,
                        "defer_loading": True,
                    },
                    "defer_loading": True,
                },
            ),
            (
                {
                    "type": "function",
                    "function": {"defer_loading": None, "name": "ls"},
                    "defer_loading": True,
                },
                {
                    "type": "function",
                    "function": {
                        "defer_loading": True,
                        "name": "ls",
                        "description": None,
                        "parameters": None,
                    },
                    "defer_loading": True,
                },
            ),
            (
                {
                    "function": {"name": "ls", "defer_loading": False},
                    "defer_loading": True,
                },
                {
                    "type": "function",
                    "function": {
                        "name": "ls",
                        "defer_loading": False,
                        "description": None,
                        "parameters": None,
                    },
                    "defer_loading": True,
                },
            ),
            (
                {
                    "type": "function",
                    "function": {"name": "ls", "x": 1},
                    "cache_control": {"a": 1},
                },
                {
                    "type": "function",
                    "function": {"name": "ls", "description": None, "parameters": None},
                    "defer_loading": None,
                },
            ),
            (
                {"type": "function", "function": {"strict": True, "name": "ls"}},
                {
                    "type": "function",
                    "function": {
                        "strict": True,
                        "name": "ls",
                        "description": None,
                        "parameters": None,
                    },
                    "defer_loading": None,
                },
            ),
        ]
        engine = Sglang(UPSTREAM)
        for sent, dumped in cases:
            with self.subTest(sent=sent):
                rendered = engine.rendered_tools([sent])
                # Compared as JSON, which keeps the order the template writes.
                self.assertEqual(json.dumps(rendered[0]), json.dumps(dumped))
        self.assertIsNone(engine.rendered_tools(None))


class Contract(unittest.TestCase):
    def test_sglang_refuses_an_engine_that_skips_tokens_in_its_stream(self) -> None:
        engine = Sglang(UPSTREAM)
        self.assertEqual(engine.problems({"stream_interval": 1}), [])
        problems = engine.problems({"stream_interval": 4})
        self.assertEqual(len(problems), 1)
        self.assertIn("stream_interval is 4", problems[0])

    def test_sglang_formats_replies_where_a_grammar_backend_runs(self) -> None:
        """SGLang holds a chat reply to a JSON response_format with a grammar
        backend, xgrammar by default, and not with none, nor where its
        configuration names no backend; llama.cpp's adapter claims none."""
        engine = Sglang(UPSTREAM)
        self.assertTrue(engine.formats_replies({"grammar_backend": "xgrammar"}))
        self.assertTrue(engine.formats_replies({"grammar_backend": "llguidance"}))
        self.assertFalse(engine.formats_replies({"grammar_backend": "none"}))
        self.assertFalse(engine.formats_replies({}))
        llama = LlamaCpp(UPSTREAM)
        self.assertFalse(llama.formats_replies({"grammar_backend": "xgrammar"}))

    def test_sglang_warns_when_the_prefill_batch_cap_splits_a_planned_batch(
        self,
    ) -> None:
        engine = Sglang(UPSTREAM)
        info = {"max_prefill_tokens": 8_192}
        self.assertEqual(engine.warnings(info, PROFILE), [])
        warnings = engine.warnings({**info, "max_prefill_tokens": 4_096}, PROFILE)
        self.assertEqual(len(warnings), 1)
        self.assertIn("max_prefill_tokens 4096", warnings[0])

    def test_sglang_reads_back_a_smaller_pool_and_the_running_cap(self) -> None:
        read = Sglang(UPSTREAM).read_back(
            {"max_total_num_tokens": 5_000, "max_running_requests": 121}, PROFILE
        )
        self.assertEqual(
            (read.kv_capacity_tokens, read.max_running_requests), (5_000, 121)
        )
        unchanged = Sglang(UPSTREAM).read_back(
            {"max_total_num_tokens": 50_000}, PROFILE
        )
        self.assertEqual(unchanged.kv_capacity_tokens, PROFILE.kv_capacity_tokens)

    def test_sglang_reads_back_the_running_cap_its_scheduler_settled_on(self) -> None:
        # A hybrid model's state slots cap the running requests below the flag,
        # which is null unless set.
        for flag in (None, 256):
            info = {
                "max_running_requests": flag,
                "internal_states": [{"effective_max_running_requests_per_dp": 129}],
            }
            read = Sglang(UPSTREAM).read_back(info, PROFILE)
            self.assertEqual(read.max_running_requests, 129)

    def test_sglang_reads_back_whether_it_mixes_decodes_into_prefill(self) -> None:
        info = {"enable_mixed_chunk": True, "chunked_prefill_size": 8_192}
        read = Sglang(UPSTREAM).read_back(info, PROFILE)
        self.assertTrue(read.mixes)
        self.assertFalse(Sglang(UPSTREAM).read_back({}, read).mixed_batches)

    def test_sglang_reads_back_the_steps_its_scheduler_runs_ahead(self) -> None:
        # The overlap scheduler, on by default, forms each step while the one
        # before it runs.
        self.assertEqual(Sglang(UPSTREAM).read_back({}, PROFILE).steps_ahead, 2)
        read = Sglang(UPSTREAM).read_back({"disable_overlap_schedule": True}, PROFILE)
        self.assertEqual(read.steps_ahead, 1)

    def test_sglang_reads_back_its_kv_page(self) -> None:
        read = Sglang(UPSTREAM).read_back({"page_size": 64}, PROFILE)
        self.assertEqual(read.page_size, 64)
        self.assertEqual(Sglang(UPSTREAM).read_back({}, read).page_size, 1)

    def test_sglang_load_sums_the_dp_ranks(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "loads": [
                        {"num_running_reqs": 3, "num_waiting_reqs": 1},
                        {"num_running_reqs": 2, "num_waiting_reqs": 0},
                    ]
                },
            )

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        self.assertEqual(
            asyncio.run(Sglang(Upstream("http://engine", http=http)).load()),
            (5, 1),
        )


class CacheMirror(unittest.TestCase):
    def setUp(self) -> None:
        """Pages of two tokens: two under the root, and after the first, a branch
        of two."""
        self.engine = Sglang(UPSTREAM)
        self.engine.page_size = 2
        self.engine.apply(
            [
                stored(1, None, (10, 11)),
                stored(2, 1, (12, 13)),
                stored(3, 1, (20, 21)),
                stored(4, 3, (22, 23)),
            ]
        )

    def test_a_prompt_reuses_its_longest_chain_of_held_pages(self) -> None:
        cached = self.engine.cached_prefix
        self.assertEqual(cached([10, 11, 12, 13, 14]), 4)
        self.assertEqual(cached([10, 11, 12, 99, 14]), 2)
        self.assertEqual(cached([10, 11, 20, 21, 22, 23, 24]), 6)
        self.assertEqual(cached([11, 10, 12, 13]), 0)

    def test_partial_ids_reuse_only_whole_known_pages_before_the_last_token(
        self,
    ) -> None:
        ids = [10, 11, 20, 21]
        self.assertEqual(self.engine.cached_prefix(ids, prompt_tokens=4), 2)
        self.assertEqual(self.engine.cached_prefix(ids[:3], prompt_tokens=6), 2)
        self.assertEqual(self.engine.claim("r", ids, prompt_tokens=6), 4)
        self.engine.apply([removed([3, 4])])
        self.assertEqual(self.engine.lost(), [("r", 2)])
        with self.assertRaises(ValueError):
            self.engine.claim("bad", ids, prompt_tokens=3)
        self.assertNotIn("bad", self.engine.claims)

    def test_a_fully_cached_prompt_of_whole_pages_recomputes_its_last_page(
        self,
    ) -> None:
        """A prefill computes the last token, and the engine matches whole pages
        within the rest."""
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13]), 2)

    def test_a_removed_page_leaves_the_mirror_with_those_after_it(self) -> None:
        engine = Sglang(UPSTREAM)
        engine.page_size = 2
        pages = [stored(k + 1, k or None, (2 * k, 2 * k + 1)) for k in range(6)]
        prompt = list(range(13))
        engine.apply(pages)
        self.assertEqual(engine.cached_prefix(prompt), 12)
        engine.apply([removed([4, 5, 6])])
        self.assertEqual(engine.cached_prefix(prompt), 6)

    def test_a_flush_empties_the_mirror_once_the_engine_flushes(self) -> None:
        answers = [400, 200]

        async def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(
                (request.method, request.url.path), ("POST", "/flush_cache")
            )
            return httpx.Response(answers.pop(0))

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        self.engine.upstream = Upstream("http://engine", http=http)
        # While it holds a request, SGLang refuses and keeps its cache.
        self.assertFalse(asyncio.run(self.engine.flush()))
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13, 99]), 4)
        self.assertTrue(asyncio.run(self.engine.flush()))
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13, 99]), 0)

    def test_a_clear_empties_the_mirror(self) -> None:
        self.engine.apply([{"type": "AllBlocksCleared"}])
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13, 14]), 0)

    def test_an_engine_without_events_holds_nothing(self) -> None:
        self.assertEqual(Engine(UPSTREAM).cached_prefix([1, 2, 3]), 0)

    def test_the_mirror_gives_the_garbage_collector_nothing_to_walk(self) -> None:
        """At page size one the mirror holds an entry per cached token, and a full
        collection walks every object the collector tracks while the event loop
        waits."""
        engine = Sglang(UPSTREAM)
        pages = [stored(k + 1, k or None, (k,)) for k in range(10_000)]
        gc.collect()
        before = len(gc.get_objects())
        engine.apply(pages)
        gc.collect()
        self.assertLess(len(gc.get_objects()) - before, 100)
        self.assertEqual(engine.cached_prefix(list(range(10_001))), 10_000)


class PrefixHashes(unittest.TestCase):
    def test_a_prompts_hashes_equal_those_its_pages_build_one_by_one(self) -> None:
        """The mirror extends a page's hash from its parent's as events arrive, and
        hashes a whole prompt at once; both must agree at every prefix."""
        rng = random.Random(0)
        for length in (1, 2, 3, 17, 300):
            ids = [rng.randrange(0, 152_000) for _ in range(length)]
            expected, value = [], HASH_SEED
            for token in ids:
                value = extend_hash(value, [token])
                expected.append(value)
            self.assertEqual([int(h) for h in prefix_hashes(ids)], expected)
        self.assertEqual(len(prefix_hashes([])), 0)


class RecurrentMirror(unittest.TestCase):
    """A hybrid model resumes a prompt only where the engine saved a recurrent
    state, the end of a run of pages it stored, and keeps few such states."""

    def setUp(self) -> None:
        self.engine = Sglang(UPSTREAM)
        self.engine.states_only = True
        self.engine.state_capacity = 2

    def test_a_prompt_resumes_only_where_a_run_of_pages_ended(self) -> None:
        cached = self.engine.cached_prefix
        self.engine.apply([run(1, None, (10, 11, 12, 13))])
        self.assertEqual(cached([10, 11, 12, 13, 14]), 4)
        # Diverging inside the run, no state lies within the shared tokens.
        self.assertEqual(cached([10, 11, 12, 99, 14]), 0)
        # A state at the prompt's last token is no use: a prefill computes it.
        self.assertEqual(cached([10, 11, 12, 13]), 0)
        self.engine.apply([run(5, 4, (14, 15))])
        self.assertEqual(cached([10, 11, 12, 13, 14, 15, 16]), 6)
        self.assertEqual(cached([10, 11, 12, 13, 14, 99, 16]), 4)

    def test_a_state_point_leaves_with_its_pages(self) -> None:
        self.engine.apply([run(1, None, (10, 11, 12, 13))])
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13, 14]), 4)
        self.engine.apply([removed([1, 2, 3, 4])])
        self.assertEqual(self.engine.cached_prefix([10, 11, 12, 13, 14]), 0)

    def test_only_the_newest_state_points_count(self) -> None:
        """The engine evicts its oldest states without an event, keeping the
        pages."""
        self.engine.apply(
            [run(1, None, (1, 2)), run(11, None, (3, 4)), run(21, None, (5, 6))]
        )
        self.assertEqual(self.engine.cached_prefix([1, 2, 9]), 0)
        self.assertEqual(self.engine.cached_prefix([3, 4, 9]), 2)
        self.assertEqual(self.engine.cached_prefix([5, 6, 9]), 2)

    def test_a_request_sent_refreshes_the_state_its_prompt_matches(self) -> None:
        self.engine.apply([run(1, None, (1, 2)), run(11, None, (3, 4))])
        asyncio.run(self.engine.acquire("r", [1, 2, 9]))
        self.engine.apply([run(21, None, (5, 6))])
        self.assertEqual(self.engine.cached_prefix([1, 2, 9]), 2)
        self.assertEqual(self.engine.cached_prefix([3, 4, 9]), 0)

    def test_a_full_prompt_with_prompt_tokens_refreshes_its_matched_state(self) -> None:
        engine = self.engine
        engine.state_capacity = 3
        engine.apply([run(i, None, (i,)) for i in range(1, 4)])
        self.assertEqual(engine.claim("waiting", [2, 9]), 1)
        lost = []
        engine.on_lost = lambda: lost.extend(engine.lost())
        asyncio.run(engine.acquire("grant", [1, 9], prompt_tokens=2))
        engine.apply([run(4, None, (4,))])
        self.assertEqual(engine.cached_prefix([1, 9]), 1)
        self.assertEqual(engine.cached_prefix([2, 9]), 0)
        self.assertEqual(lost, [("waiting", 0)])

    def test_a_partial_match_keeps_existing_states_without_promoting_the_prefix(
        self,
    ) -> None:
        engine = self.engine
        engine.state_capacity = 3
        engine.apply([run(1, None, (1,)), run(2, None, (2,)), run(3, 1, (3,))])
        self.assertEqual(engine.claim("waiting", [2, 0]), 1)
        self.assertEqual(engine.claim("unknown", [1], prompt_tokens=3), 1)
        asyncio.run(engine.acquire("unknown", [1], prompt_tokens=3))
        engine.apply([run(4, None, (4,))])
        self.assertEqual(engine.cached_prefix([1, 0]), 0)
        self.assertEqual(engine.cached_prefix([2, 0]), 1)
        self.assertEqual(engine.cached_prefix([1, 3, 0]), 2)
        self.assertEqual(engine.lost(), [])
        self.assertEqual(list(engine.claims), ["waiting"])

    def test_a_waiting_request_counts_on_less_once_its_state_point_goes(self) -> None:
        self.engine.apply([run(1, None, (1, 2, 3, 4))])
        self.assertEqual(self.engine.claim("r", [1, 2, 3, 4, 5]), 4)
        self.assertEqual(self.engine.lost(), [])
        self.engine.apply([run(11, None, (7, 8)), run(21, None, (9, 10))])
        self.assertEqual(self.engine.lost(), [("r", 0)])
        self.assertEqual(self.engine.lost(), [])

    def test_a_waiting_request_falls_back_to_a_shallower_state(self) -> None:
        self.engine.state_capacity = 3
        self.engine.apply([run(1, None, (1, 2)), run(3, 2, (3, 4))])
        self.assertEqual(self.engine.claim("r", [1, 2, 3, 4, 5]), 4)
        self.engine.apply([removed([3, 4])])
        self.assertEqual(self.engine.lost(), [("r", 2)])

    def test_a_waiting_requests_estimate_never_rises(self) -> None:
        """A state point stored after the request arrived could have let it reuse
        more, but it plans with what it counted on."""
        self.engine.apply([run(1, None, (1, 2))])
        self.assertEqual(self.engine.claim("r", [1, 2, 3, 4, 5]), 2)
        self.engine.apply([run(3, 2, (3, 4)), run(11, None, (8, 9))])
        self.assertEqual(self.engine.lost(), [])

    def test_a_request_released_or_sent_is_no_longer_reported(self) -> None:
        self.engine.apply([run(1, None, (1, 2))])
        self.engine.claim("a", [1, 2, 3])
        self.engine.claim("b", [1, 2, 3])
        self.engine.release("a")
        asyncio.run(self.engine.acquire("b", [1, 2, 3]))
        self.engine.apply([removed([1, 2])])
        self.assertEqual(self.engine.lost(), [])

    def test_a_clear_leaves_every_waiting_request_nothing(self) -> None:
        self.engine.apply([run(1, None, (1, 2))])
        self.engine.claim("r", [1, 2, 3])
        self.engine.apply([{"type": "AllBlocksCleared"}])
        self.assertEqual(self.engine.lost(), [("r", 0)])

    def test_a_shrink_is_reported_as_the_events_arrive(self) -> None:
        reported = []
        self.engine.on_lost = lambda: reported.extend(self.engine.lost())
        self.engine.apply([run(1, None, (1, 2))])
        self.engine.claim("r", [1, 2, 3])
        self.engine.apply([removed([1, 2])])
        self.assertEqual(reported, [("r", 0)])

    def test_the_engine_tells_a_hybrid_model_and_its_state_slots(self) -> None:
        info = {
            "page_size": 1,
            "uses_mamba_radix_cache": True,
            "internal_states": [{"max_mamba_cache_size": 645}],
        }
        engine = Sglang(UPSTREAM)
        with self.assertLogs("nimbus", "INFO"):
            asyncio.run(engine.start(info))
        self.assertTrue(engine.states_only)
        self.assertEqual(engine.state_capacity, 645)
        # Without a count of its states, nothing counts as cached.
        engine = Sglang(UPSTREAM)
        with self.assertLogs("nimbus", "WARNING"):
            asyncio.run(engine.start({**info, "internal_states": [{}]}))
        engine.apply([run(1, None, (1, 2))])
        self.assertEqual(engine.cached_prefix([1, 2, 3]), 0)

    def test_a_long_run_applied_in_parts_mirrors_as_it_would_whole(self) -> None:
        """Only the last part of a run ends at its state point; a removal in parts
        removes the same pages."""
        tokens = tuple(range(100, 100 + 2 * Sglang.PART_PAGES + 7))
        whole, parted = Sglang(UPSTREAM), Sglang(UPSTREAM)
        for engine in (whole, parted):
            engine.states_only = True
            engine.state_capacity = 4
        events = [run(1, None, tokens), removed(list(range(1_000, 2_500)))]
        whole.apply(events)
        for event in events:
            parts = parted.parts(event)
            self.assertGreater(len(parts), 1)
            for part, run_end in parts:
                parted.apply_event(part, run_end=run_end)
        self.assertEqual(list(parted.states), list(whole.states))
        for length in (500, 999, 1_000, len(tokens), len(tokens) + 1):
            prompt = [*tokens, 7][:length]
            self.assertEqual(
                parted.cached_prefix(prompt), whole.cached_prefix(prompt), length
            )


class CacheEvents(unittest.TestCase):
    def test_state_counts_sequence_gaps_and_leaves_a_flush_out(self) -> None:
        async def run() -> None:
            publisher = zmq.asyncio.Context.instance().socket(zmq.XPUB)
            endpoint = "inproc://nimbus-cache-state"
            publisher.bind(endpoint)
            config = {"publisher": "zmq", "endpoint": endpoint}
            service = service_for("fcfs")
            service.local.http = mock_client(
                "http://engine",
                {
                    "/server_info": {**ENGINE_INFO, "kv_events_config": config},
                    "/flush_cache": {},
                },
            )
            app = create_app(service)
            try:
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://router"
                    ) as client,
                ):
                    await asyncio.wait_for(publisher.recv(), 2)  # the subscription
                    state = (await client.get("/router/state")).json()
                    self.assertEqual(state["engine"], "sglang")
                    self.assertEqual(state["capabilities"], {"flush": True})
                    self.assertEqual(
                        state["cache_mirror"],
                        {
                            "kind": "zmq",
                            "subscribed": True,
                            "batches": 0,
                            "last_batch_age_ms": None,
                            "sequence_gap_resets": 0,
                            "prefilled": 0,
                            "silent_logged": False,
                            "pages": 0,
                        },
                    )
                    batch = msgspec.msgpack.encode(
                        [0.0, [stored(1, None, (42,))], None]
                    )
                    with (
                        mock.patch(
                            "llm_nimbus.engines.sglang_events.time", wraps=time
                        ) as clock,
                        self.assertLogs("nimbus", level="WARNING"),
                    ):
                        clock.monotonic.return_value = 10.0
                        for number in (0, 2):
                            await publisher.send_multipart(
                                [b"", number.to_bytes(8, "big"), batch]
                            )
                        async with asyncio.timeout(2):
                            while service.engine.batches < 2:
                                await asyncio.sleep(0.001)
                        clock.monotonic.return_value = 11.25
                        cache = (await client.get("/router/state")).json()[
                            "cache_mirror"
                        ]
                    self.assertEqual(cache["batches"], 2)
                    self.assertEqual(cache["last_batch_age_ms"], 1_250.0)
                    self.assertEqual(cache["sequence_gap_resets"], 1)
                    self.assertEqual(cache["pages"], 1)
                    self.assertEqual(service.engine.cached_prefix([42, 7]), 1)
                    # Even if the post-gap batch fails to decode, on_lost fires at once.
                    self.assertEqual(service.engine.claim("gap-wait", [42, 7]), 1)
                    notified: list[list[tuple[str, int]]] = []
                    orig_on_lost = service.engine.on_lost
                    service.engine.on_lost = lambda: notified.append(
                        service.engine.lost()
                    )
                    try:
                        with self.assertLogs("nimbus", level="WARNING"):
                            await publisher.send_multipart(
                                [b"", (5).to_bytes(8, "big"), b"\xc1"]
                            )
                            async with asyncio.timeout(2):
                                while service.engine.sequence != 5:
                                    await asyncio.sleep(0.001)
                        self.assertEqual(notified, [[("gap-wait", 0)]])
                        await publisher.send_multipart(
                            [b"", (6).to_bytes(8, "big"), batch]
                        )
                        async with asyncio.timeout(2):
                            while service.engine.batches < 3:
                                await asyncio.sleep(0.001)
                    finally:
                        service.engine.on_lost = orig_on_lost
                    self.assertEqual(
                        (await client.post("/router/flush")).status_code, 200
                    )
                    flushed = (await client.get("/router/state")).json()["cache_mirror"]
                    self.assertEqual(flushed["pages"], 0)
                    self.assertEqual(flushed["sequence_gap_resets"], 2)
            finally:
                publisher.close(linger=0)
            self.assertFalse(service.engine.cache_state()["subscribed"])

        asyncio.run(run())

    def test_a_bad_run_neither_installs_pages_nor_refreshes_a_state(self) -> None:
        engine = Sglang(UPSTREAM)
        engine.recurrent_model({"max_mamba_cache_size": 2})
        engine.apply([run(1, None, (1,)), run(2, None, (2,))])
        engine.claim("waiting", [1, 9])
        event = run(3, None, (3, 4))
        for fields in (
            {"block_hashes": [3, True]},
            {"block_hashes": "34"},
            {"parent_block_hash": False},
            {"block_size": 0},
            {"block_size": -1},
            {"block_size": True},
            {"block_size": 1.0},
            {"block_size": 2, "token_ids": [1, 2, 3]},
            {"token_ids": [1, 2, 3]},
            {"token_ids": [3, -1]},
            {"token_ids": [3, False]},
            {"token_ids": [3, "4"]},
            {"block_hashes": [1], "token_ids": []},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                engine.store({**event, **fields})
        with self.assertRaises(ValueError):
            engine.remove(removed([1, None]))
        self.assertEqual((len(engine.hashes), len(engine.pages)), (2, 2))
        self.assertEqual(list(engine.states), [1, 2])
        self.assertEqual(engine.lost(), [])

    def test_follower_skips_whole_bad_runs_and_keeps_receiving(self) -> None:
        engine = Sglang(UPSTREAM)
        engine.recurrent_model({"max_mamba_cache_size": 2})
        engine.apply([run(1, None, (1,))])
        size = engine.PART_PAGES
        bad = run(3, None, tuple(range(size + 1)))
        bad["token_ids"][-1] = -1
        batches = [
            None,
            [bad, removed([1] * size + [None]), {"type": "BlockStored"}, None],
            [run(2, None, (2,))],
        ]
        socket = mock.Mock()
        socket.recv_multipart = mock.AsyncMock(
            side_effect=[
                *(
                    [b"", b"", msgspec.msgpack.encode([0, events])]
                    for events in batches
                ),
                asyncio.CancelledError,
            ]
        )
        with (
            self.assertLogs("nimbus", "WARNING"),
            self.assertRaises(asyncio.CancelledError),
        ):
            asyncio.run(engine.follow(socket))
        self.assertEqual((len(engine.hashes), len(engine.pages)), (2, 2))
        self.assertEqual(list(engine.states), [1, 2])
        socket.close.assert_called_once_with(linger=0)

    def test_the_mirror_follows_events_published_over_zmq(self) -> None:
        """SGLang's wire format: a topic, an 8-byte sequence number, and a msgpack
        array of a timestamp, the events as tagged maps, and the DP rank. The engine
        finds the endpoint in its server info and connects on the engine's host,
        including dual-stack localhost against SGLang's default IPv4 publisher."""

        async def run(bind_address: str, engine_url: str) -> int:
            publisher = zmq.asyncio.Context.instance().socket(zmq.PUB)
            port = publisher.bind_to_random_port(bind_address)
            config = {"publisher": "zmq", "endpoint": f"tcp://*:{port}"}
            info = {"page_size": 2, "kv_events_config": json.dumps(config)}
            upstream = Upstream(engine_url)
            engine = Sglang(upstream)
            await engine.start(info)
            batch = msgspec.msgpack.encode([0.0, [stored(1, None, (10, 11))], None])
            try:
                # A subscriber misses what is published before it connects, so
                # publish until the page arrives.
                for seq in range(200):
                    frames = [b"", seq.to_bytes(8, "big"), batch]
                    await publisher.send_multipart(frames)
                    await asyncio.sleep(0.01)
                    if engine.cached_prefix([10, 11, 12]):
                        break
                return engine.cached_prefix([10, 11, 12])
            finally:
                await engine.stop()
                publisher.close(linger=0)
                await upstream.aclose()

        self.assertEqual(
            asyncio.run(run("tcp://127.0.0.1", "http://127.0.0.1:30000")), 2
        )
        self.assertEqual(asyncio.run(run("tcp://*", "http://localhost:30000")), 2)

    def test_the_router_takes_the_role_the_publisher_leaves(self) -> None:
        """SGLang's publisher binds a wildcard, IPC, or in-process endpoint, or any
        endpoint with bind set, and otherwise connects to it."""
        binds = [
            {"endpoint": "tcp://*:5557"},
            {"endpoint": "tcp://0.0.0.0:5557"},
            {"endpoint": "tcp://[::]:5557"},
            {"endpoint": "ipc:///tmp/events"},
            {"endpoint": "tcp://127.0.0.1:5557", "bind": True},
            {},
        ]
        connects = [
            {"endpoint": "tcp://127.0.0.1:5557"},
            {"endpoint": "tcp://*:5557", "bind": False},
        ]
        for config in binds:
            self.assertTrue(publisher_binds(config), config)
        for config in connects:
            self.assertFalse(publisher_binds(config), config)
        self.assertEqual(on_host("tcp://*:5557", "10.0.0.2"), "tcp://10.0.0.2:5557")
        self.assertEqual(on_host("tcp://[::]:5557", "h"), "tcp://h:5557")
        self.assertEqual(on_host("tcp://1.2.3.4:5557", "h"), "tcp://1.2.3.4:5557")

    def test_a_publisher_that_would_connect_is_an_error(self) -> None:
        """Given a specific address and no bind, SGLang's publisher connects to it,
        as to a collector, so no event would reach the router: say so, rather than
        plan without a cache in silence."""
        config = {"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557"}
        engine = Sglang(UPSTREAM)
        with self.assertLogs("nimbus", "ERROR") as logs:
            asyncio.run(engine.start({"kv_events_config": json.dumps(config)}))
        self.assertIn('"bind": true', logs.output[0])
        self.assertIsNone(engine.task)

    def test_an_override_endpoint_follows_a_forwarded_publisher(self) -> None:
        """Across a port forward or a container bridge, /server_info names the
        engine's internal loopback endpoint, while the router connects to the
        forwarded endpoint it was given, resolving a wildcard against the engine's
        host and filtering by the publisher's topic."""

        async def run(override_template: str, engine_url: str) -> tuple[int, int]:
            publisher = zmq.asyncio.Context.instance().socket(zmq.PUB)
            port = publisher.bind_to_random_port("tcp://127.0.0.1")
            config = {
                "publisher": "zmq",
                "endpoint": "tcp://127.0.0.1:1",
                "bind": True,
                "topic": "kv.",
            }
            info = {"page_size": 2, "kv_events_config": json.dumps(config)}
            upstream = Upstream(engine_url)
            engine = Sglang(
                upstream, kv_events_endpoint=override_template.format(port=port)
            )
            await engine.start(info)
            other = msgspec.msgpack.encode([0.0, [stored(9, None, (90, 91))], None])
            batch = msgspec.msgpack.encode([0.0, [stored(1, None, (10, 11))], None])
            try:
                for seq in range(200):
                    await publisher.send_multipart(
                        [b"other.0", (999).to_bytes(8, "big"), other]
                    )
                    await publisher.send_multipart(
                        [b"kv.0", seq.to_bytes(8, "big"), batch]
                    )
                    await asyncio.sleep(0.01)
                    if engine.cached_prefix([10, 11, 12]):
                        break
                return (
                    engine.cached_prefix([10, 11, 12]),
                    engine.cached_prefix([90, 91, 92]),
                )
            finally:
                await engine.stop()
                publisher.close(linger=0)
                await upstream.aclose()

        self.assertEqual(
            asyncio.run(
                run("tcp://127.0.0.1:{port}", "http://host.docker.internal:30000")
            ),
            (2, 0),
        )
        self.assertEqual(
            asyncio.run(run("tcp://*:{port}", "http://127.0.0.1:30000")),
            (2, 0),
        )

    def test_an_override_endpoint_still_checks_the_engines_publisher(self) -> None:
        """An override replaces only the address connected to: page size and hybrid
        state slots are still read, an engine that publishes no ZMQ events opens no
        socket, and a publisher configured to connect rather than bind is still
        logged as an error naming the engine's own endpoint."""
        hybrid = {
            "page_size": 4,
            "uses_mamba_radix_cache": True,
            "internal_states": [{"max_mamba_cache_size": 32}],
        }
        for extra in ({}, {"kv_events_config": {"publisher": "null"}}):
            engine = Sglang(UPSTREAM, kv_events_endpoint="tcp://127.0.0.1:15557")
            with self.assertLogs("nimbus", "WARNING") as logs:
                asyncio.run(engine.start({**hybrid, **extra}))
            self.assertEqual((engine.page_size, engine.state_capacity), (4, 32))
            self.assertTrue(engine.states_only)
            self.assertIsNone(engine.task)
            self.assertTrue(
                any("the engine publishes no cache events" in m for m in logs.output)
            )
        for bad in (
            {"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557"},
            {"publisher": "zmq", "endpoint": "tcp://*:5557", "bind": False},
        ):
            engine = Sglang(UPSTREAM, kv_events_endpoint="tcp://127.0.0.1:15557")
            with self.assertLogs("nimbus", "ERROR") as logs:
                asyncio.run(engine.start({"kv_events_config": bad}))
            self.assertIn(bad["endpoint"], logs.output[0])
            self.assertIsNone(engine.task)

    def test_ipv6_hosts_and_endpoint_validation(self) -> None:
        """Wildcard endpoints bracket a bare IPv6 host, as httpx's URL.host gives
        one, ZMQ_IPV6 is enabled only for IPv6 literals and IPv6-only hostnames, and
        malformed override endpoints are rejected before mutating mirror state."""
        self.assertEqual(on_host("tcp://*:5557", "::1"), "tcp://[::1]:5557")
        self.assertEqual(on_host("tcp://[::]:5557", "::1"), "tcp://[::1]:5557")
        self.assertEqual(on_host("tcp://*:5557", "[::1]"), "tcp://[::1]:5557")
        self.assertEqual(on_host("ipc://*:5557", "10.0.0.2"), "ipc://*:5557")
        for good in (
            "tcp://127.0.0.1:5557",
            "tcp://host.docker.internal:15557",
            "tcp://*:5557",
            "tcp://:::5557",
            "tcp://[::]:5557",
            "tcp://[::1]:5557",
            "tcp://[2001:db8::1]:5557",
            "ipc:///tmp/sglang.sock",
            "ipc:///tmp/cache events/sglang.sock",
            "inproc://kv-events",
        ):
            self.assertTrue(valid_endpoint(good), good)
        self.assertFalse(valid_endpoint("inproc://kv-events", allow_inproc=False))
        self.assertTrue(
            valid_endpoint("ipc:///tmp/cache events/sglang.sock", allow_inproc=False)
        )
        for invalid in (
            "",
            "http://127.0.0.1:5557",
            "127.0.0.1:5557",
            "tcp://127.0.0.1",
            "tcp://:5557",
            "tcp://127.0.0.1:0",
            "tcp://127.0.0.1:65536",
            "tcp://127.0.0.1:abc",
            "tcp://127.0.0.1/path:5557",
            "tcp://eth0;127.0.0.1:5557",
            "tcp://127.0.0.1:0;127.0.0.1:5557",
            "tcp://[::1:5557",
            "tcp://[2001:db8:::1]:5557",
            "tcp://[not-ipv6]:5557",
            "tcp://[::1]:5557 ",
            "tcp://::1:5557",
            "ipc://   ",
            "ipc:///tmp/bad\nsock",
        ):
            self.assertFalse(valid_endpoint(invalid), invalid)
            engine = Sglang(UPSTREAM, kv_events_endpoint=invalid)
            with self.assertRaises(ValueError, msg=invalid):
                asyncio.run(
                    engine.start(
                        {
                            "page_size": 16,
                            "uses_mamba_radix_cache": True,
                            "internal_states": [{"max_mamba_cache_size": 8}],
                            "kv_events_config": {"publisher": "zmq"},
                        }
                    )
                )
            self.assertEqual(engine.page_size, 1)
            self.assertFalse(engine.states_only)
            self.assertIsNone(engine.task)

        async def check_families() -> None:
            self.assertFalse(await uses_ipv6("tcp://127.0.0.1:5557"))
            self.assertTrue(await uses_ipv6("tcp://[::1]:5557"))
            self.assertFalse(await uses_ipv6("ipc:///tmp/sglang.sock"))
            loop = asyncio.get_running_loop()
            v4 = [(0, 0, 0, "", ("10.0.0.2", 5557))]
            v6 = [(0, 0, 0, "", ("fd00::2", 5557, 0, 0))]
            with mock.patch.object(
                loop, "getaddrinfo", mock.AsyncMock(return_value=v4)
            ):
                self.assertFalse(await uses_ipv6("tcp://v4.internal:5557"))
            with mock.patch.object(
                loop, "getaddrinfo", mock.AsyncMock(return_value=v6)
            ):
                self.assertTrue(await uses_ipv6("tcp://v6.internal:5557"))
            with mock.patch.object(
                loop, "getaddrinfo", mock.AsyncMock(return_value=[*v6, *v4])
            ):
                self.assertFalse(await uses_ipv6("tcp://dual.internal:5557"))
            with mock.patch.object(
                loop, "getaddrinfo", mock.AsyncMock(side_effect=OSError("no dns"))
            ):
                self.assertFalse(await uses_ipv6("tcp://offline.internal:5557"))

        asyncio.run(check_families())

    def test_ipv6_loopback_receives_cache_events(self) -> None:
        """A tunnel or forwarder listening on IPv6 reaches an IPv6 subscriber."""

        async def run_ipv6() -> int:
            publisher = zmq.asyncio.Context.instance().socket(zmq.PUB)
            publisher.setsockopt(zmq.IPV6, 1)
            try:
                port = publisher.bind_to_random_port("tcp://[::1]")
            except zmq.ZMQError as err:
                publisher.close(linger=0)
                if err.errno in (
                    errno.EADDRNOTAVAIL,
                    errno.EAFNOSUPPORT,
                    errno.EPROTONOSUPPORT,
                    errno.ENODEV,
                ):
                    self.skipTest(f"IPv6 loopback unavailable: {err}")
                raise
            config = {"publisher": "zmq", "endpoint": f"tcp://[::]:{port}"}
            info = {"page_size": 2, "kv_events_config": json.dumps(config)}
            upstream = Upstream("http://[::1]:30000")
            engine = Sglang(upstream)
            await engine.start(info)
            batch = msgspec.msgpack.encode([0.0, [stored(1, None, (10, 11))], None])
            try:
                for seq in range(200):
                    await publisher.send_multipart([b"", seq.to_bytes(8, "big"), batch])
                    await asyncio.sleep(0.01)
                    if engine.cached_prefix([10, 11, 12]):
                        break
                return engine.cached_prefix([10, 11, 12])
            finally:
                await engine.stop()
                publisher.close(linger=0)
                await upstream.aclose()

        self.assertEqual(asyncio.run(run_ipv6()), 2)

    def test_batches_that_never_arrived_start_the_mirror_over(self) -> None:
        """A page a missing batch removed would otherwise stay in the mirror."""
        engine = Sglang(UPSTREAM)
        engine.page_size = 2
        engine.check_sequence((0).to_bytes(8, "big"))
        engine.apply([stored(1, None, (10, 11))])
        engine.check_sequence((1).to_bytes(8, "big"))
        self.assertEqual(engine.cached_prefix([10, 11, 12]), 2)
        with self.assertLogs("nimbus", "WARNING"):
            engine.check_sequence((5).to_bytes(8, "big"))
        self.assertEqual(engine.cached_prefix([10, 11, 12]), 0)
        # A restarted engine numbers its batches from zero again.
        engine.apply([stored(1, None, (10, 11))])
        with self.assertLogs("nimbus", "WARNING"):
            engine.check_sequence((0).to_bytes(8, "big"))
        self.assertEqual(engine.cached_prefix([10, 11, 12]), 0)

    def test_prefills_with_no_event_arriving_are_reported_once(self) -> None:
        """Events that never reach the router leave every prompt planned as
        uncached, so say so."""
        engine = Sglang(UPSTREAM)

        async def run() -> None:
            engine.task = asyncio.create_task(asyncio.sleep(0))
            await engine.task

        asyncio.run(run())
        for k in range(Sglang.SILENT_AFTER - 1):
            engine.release(f"r{k}", prefilled=True)
        with self.assertLogs("nimbus", "ERROR") as logs:
            engine.release("last", prefilled=True)
            engine.release("after", prefilled=True)
        self.assertEqual(len(logs.records), 1)
        state = engine.cache_state()
        self.assertEqual(state["prefilled"], Sglang.SILENT_AFTER + 1)
        self.assertTrue(state["silent_logged"])

    def test_a_timer_due_fires_while_a_long_batch_is_applied(self) -> None:
        """Applying events yields to the event loop once its time budget runs out,
        so a cutoff due meanwhile is not held behind the rest of the batch."""

        class Socket:
            """Receives one batch at once, as a backlog does, and then waits."""

            def __init__(self, batch: bytes) -> None:
                self.frames = [b"", (0).to_bytes(8, "big"), batch]

            async def recv_multipart(self) -> list[bytes]:
                if self.frames is None:
                    await asyncio.Event().wait()
                frames, self.frames = self.frames, None
                return frames

            def close(self, linger: int = 0) -> None:
                pass

        engine = Sglang(UPSTREAM)
        engine.YIELD_S = 0.0
        tokens = tuple(range(3 * Sglang.PART_PAGES))
        batch = msgspec.msgpack.encode([0.0, [run(1, None, tokens)], None])
        held_at_timer = []

        async def run_follow() -> None:
            task = asyncio.create_task(engine.follow(Socket(batch)))
            # The follower takes the batch and applies its first part.
            await asyncio.sleep(0)
            asyncio.get_running_loop().call_soon(
                lambda: held_at_timer.append(len(engine.hashes))
            )
            while engine.cached_prefix([*tokens, 0]) < len(tokens):
                await asyncio.sleep(0)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(run_follow())
        self.assertEqual(len(held_at_timer), 1)
        self.assertLess(held_at_timer[0], len(tokens))


class SglangAborts(unittest.TestCase):
    def test_no_id_a_request_is_sent_with_begins_with_another(self) -> None:
        """SGLang aborts every request whose id begins with the one it is given; and
        a request sent again gets a new id, which the engine cannot still hold."""
        engine = Sglang(UPSTREAM)

        async def send(request_ids: list[str]) -> list[str]:
            return [(await engine.acquire(r, [1, 2]))["rid"] for r in request_ids]

        rids = asyncio.run(send(["r1", "r10", "r1", "calibration-1", "calibration-10"]))
        self.assertEqual(len(set(rids)), len(rids))
        for rid in rids:
            self.assertEqual([r for r in rids if r.startswith(rid)], [rid])

    def test_an_abort_names_the_id_the_request_was_sent_with(self) -> None:
        """Only a request the engine holds is aborted: once released, or never sent,
        it has nothing to abort. Stopping waits for the aborts sent."""
        posted = []

        async def handler(request: httpx.Request) -> httpx.Response:
            posted.append((request.url.path, json.loads(request.content)))
            return httpx.Response(200)

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        engine = Sglang(Upstream("http://engine", http=http))

        async def run() -> str:
            rid = (await engine.acquire("r1", [1, 2]))["rid"]
            engine.abort("r1")
            engine.release("r1")
            engine.abort("r1")
            engine.abort("r2")
            await engine.stop()
            return rid

        rid = asyncio.run(run())
        self.assertEqual(posted, [("/abort_request", {"rid": rid})])


# llama.cpp -------------------------------------------------------------------------

LLAMA_INFO = {
    "build_info": "b12110-cd959bae9",
    "total_slots": 4,
    "n_ctx": 8_192,
    "n_batch": 512,
    "n_batch_at_least": False,
    "splits": [],
    "probe_passes": [512, 256],
    "probe_reused": [768, 768],
}
# A sliding-window model: the engine splits off a prompt's last 4 + 512 and last
# 4 tokens to save context checkpoints.
SPLIT_INFO = {**LLAMA_INFO, "splits": [512, 4], "probe_passes": [256, 508, 4]}


async def probe(server: FakeLlamaServer) -> dict:
    upstream = server.upstream()
    try:
        return await LlamaCpp(upstream).info()
    finally:
        await upstream.aclose()


class LlamaCppContract(unittest.TestCase):
    def test_reads_back_the_slots_their_context_and_the_measured_batch(self) -> None:
        read = LlamaCpp(UPSTREAM).read_back(LLAMA_INFO, PROFILE)
        self.assertEqual(
            (
                read.max_running_requests,
                read.chunk_size_tokens,
                read.context_tokens,
                read.kv_capacity_tokens,
            ),
            (4, 512, 8_192, 10_000),
        )
        self.assertTrue(read.mixes and read.slot_order)
        self.assertEqual(read.steps_ahead, 1)
        # Four slots of 2,048 tokens hold less than the profile's pool.
        smaller = LlamaCpp(UPSTREAM).read_back({**LLAMA_INFO, "n_ctx": 2_048}, PROFILE)
        self.assertEqual(
            (smaller.context_tokens, smaller.kv_capacity_tokens), (2_048, 8_192)
        )
        self.assertEqual(
            LlamaCpp(UPSTREAM).read_back(SPLIT_INFO, PROFILE).tail_tokens, (512, 4)
        )

    def test_refuses_passes_it_does_not_plan_and_slots_that_lose_their_prompt(
        self,
    ) -> None:
        engine = LlamaCpp(UPSTREAM)
        self.assertEqual(engine.problems(LLAMA_INFO), [])
        self.assertEqual(engine.problems(SPLIT_INFO), [])
        # Passes the batch size and split points do not give.
        split = engine.problems({**LLAMA_INFO, "probe_passes": [256, 508, 4]})
        self.assertEqual(len(split), 1)
        self.assertIn("[512, 256]", split[0])
        # With the host prompt cache, a new task clears every idle slot.
        lost = engine.problems({**LLAMA_INFO, "probe_reused": [0, 768]})
        self.assertEqual(len(lost), 1)
        self.assertIn("--cache-ram 0", lost[0])

    def test_the_probe_measures_the_batch_size_and_checks_retention(self) -> None:
        """A long prompt's first pass gives the batch size; a batch and a half then
        takes a full pass and the rest, and survives a request in another slot."""
        info = asyncio.run(
            probe(FakeLlamaServer(PROFILE.step, n_ctx=4_096, n_batch=300))
        )
        self.assertEqual(
            (info["n_batch"], info["splits"], info["probe_passes"]),
            (300, [], [300, 150]),
        )
        self.assertEqual(info["probe_reused"], [450, 450])
        self.assertEqual((info["total_slots"], info["n_ctx"]), (8, 4_096))
        self.assertEqual(LlamaCpp(UPSTREAM).problems(info), [])
        forgetful = FakeLlamaServer(PROFILE.step, n_batch=300, reuse=False)
        self.assertEqual(asyncio.run(probe(forgetful))["probe_reused"], [0, 450])

    def test_the_probe_finds_where_the_engine_splits_a_prompts_last_tokens(
        self,
    ) -> None:
        """The 450-token prompt takes 300, stops 104 tokens before its end, then 4
        before it, and the slot still resumes the whole prompt."""
        server = FakeLlamaServer(
            PROFILE.step, n_ctx=4_096, n_batch=300, splits=(104, 4)
        )
        info = asyncio.run(probe(server))
        self.assertEqual(
            (info["splits"], info["probe_passes"], info["probe_reused"]),
            ([104, 4], [300, 46, 100, 4], [450, 450]),
        )
        self.assertEqual(LlamaCpp(UPSTREAM).problems(info), [])

    def test_load_counts_the_slots_processing(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            slots = [{"id": i, "is_processing": i < 3} for i in range(4)]
            return httpx.Response(200, json=slots)

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        self.assertEqual(
            asyncio.run(LlamaCpp(Upstream("http://engine", http=http)).load()),
            (3, 0),
        )


class Slots(unittest.TestCase):
    """The router puts every local request in a slot of its choosing, and mirrors
    the prompt each slot last ran."""

    def setUp(self) -> None:
        self.engine = LlamaCpp(UPSTREAM)
        self.engine.slots = [Slot() for _ in range(3)]

    def run_request(self, request_id: str, ids: list[int], prefilled=True) -> int:
        """Claim, send, and release a request; the slot it ran in."""
        self.engine.claim(request_id, ids)
        fields = asyncio.run(self.engine.acquire(request_id, ids))
        self.engine.release(request_id, prefilled)
        return fields["id_slot"]

    def test_a_request_goes_back_to_the_slot_that_holds_its_prefix(self) -> None:
        self.assertEqual(self.run_request("a", list(range(10))), 0)
        self.assertEqual(self.run_request("b", list(range(50, 60))), 1)
        follow_up = list(range(12))
        self.assertEqual(self.engine.claim("c", follow_up), 10)
        fields = asyncio.run(self.engine.acquire("c", follow_up))
        self.assertEqual(
            fields, {"id_slot": 0, "cache_prompt": True, "timings_per_token": True}
        )

    def test_a_whole_prompt_held_still_computes_its_last_token(self) -> None:
        self.run_request("a", list(range(10)))
        self.assertEqual(self.engine.claim("b", list(range(10))), 9)

    def test_a_prefix_below_the_similarity_threshold_is_not_claimed(self) -> None:
        self.run_request("a", list(range(10)))
        prompt = [0, *range(100, 200)]
        self.assertEqual(self.engine.claim("b", prompt), 0)
        self.assertEqual(asyncio.run(self.engine.acquire("b", prompt))["id_slot"], 1)

    def test_a_shared_system_prompt_leaves_a_slot_to_its_session(self) -> None:
        """A new session that shares only the system prompt with a slot would
        discard most of that session's turns there, so it takes an empty slot;
        the session's next turn, which continues the whole prompt, claims it."""
        system, history = list(range(50)), list(range(1_000, 1_150))
        self.run_request("a", system + history)
        newcomer = system + list(range(2_000, 2_050))
        self.assertEqual(self.engine.claim("b", newcomer), 0)
        self.assertEqual(asyncio.run(self.engine.acquire("b", newcomer))["id_slot"], 1)
        follow_up = system + history + list(range(3_000, 3_020))
        self.assertEqual(self.engine.claim("c", follow_up), 200)

    def test_without_a_home_a_request_takes_an_empty_slot_then_the_oldest(
        self,
    ) -> None:
        for request_id, start in (("a", 0), ("b", 100), ("c", 200)):
            self.run_request(request_id, list(range(start, start + 10)))
        self.assertEqual(self.run_request("d", list(range(300, 310))), 0)
        self.assertEqual(self.run_request("e", list(range(400, 410))), 1)

    def test_a_waiting_request_keeps_its_home_until_every_idle_slot_is_one(
        self,
    ) -> None:
        for request_id, start in (("a", 0), ("b", 100), ("c", 200)):
            self.run_request(request_id, list(range(start, start + 10)))
        self.engine.claim("a2", list(range(12)))
        # The oldest slot is a's home, so a request without one takes the next.
        self.assertEqual(self.run_request("x", list(range(300, 310))), 1)
        self.engine.claim("b2", list(range(300, 312)))
        self.engine.claim("c2", list(range(200, 212)))
        # Every idle slot is a home now: the oldest goes, and its claim lapses.
        self.assertEqual(self.run_request("y", list(range(500, 510))), 0)
        self.assertNotIn("a2", self.engine.claims)
        self.assertEqual(self.engine.lost(), [("a2", 0)])
        self.assertEqual(self.engine.lost(), [])

    def test_a_claim_the_router_counts_on_goes_last(self) -> None:
        """With every idle slot a home, a request without one takes the slot of a
        claimant the router does not count on before one it does."""
        for request_id, start in (("a", 0), ("b", 100), ("c", 200)):
            self.run_request(request_id, list(range(start, start + 10)))
        for request_id, start in (("a2", 0), ("b2", 100), ("c2", 200)):
            self.engine.claim(request_id, list(range(start, start + 12)))
        fields = asyncio.run(
            self.engine.acquire("x", list(range(500, 510)), {"a2"}.__contains__)
        )
        # a2's slot is the oldest, but the router counts on it; b2's is next.
        self.assertEqual(fields["id_slot"], 1)
        self.assertEqual(self.engine.lost(), [("b2", 0)])
        self.assertEqual(self.engine.claims, {"a2": 0, "c2": 2})

    def test_with_checkpoints_a_prompt_resumes_at_the_newest_one_it_shares(
        self,
    ) -> None:
        """On a sliding-window model the slot's window may be recycled, so a prompt
        resumes from a checkpoint: the engine saves one where each of a prompt's
        last two passes begins, searches them newest first for one within the
        shared prefix, and resumes a token short of it."""
        self.engine.splits = (516, 4)
        first = list(range(1_000))
        self.run_request("a", first)
        self.assertEqual(self.engine.slots[0].checkpoints, [484, 996])
        second = first + list(range(5_000, 5_400))
        self.assertEqual(self.engine.claim("b", second), 995)
        asyncio.run(self.engine.acquire("b", second))
        self.engine.release("b", prefilled=True)
        # The second prompt's last two passes began where it resumed and 4 tokens
        # before its end.
        self.assertEqual(self.engine.slots[0].checkpoints, [484, 996, 995, 1_396])
        # A prompt that leaves the session after its first turn finds the newest
        # checkpoint within the first prompt, the one the second turn resumed at.
        branch = first + list(range(9_000, 9_100))
        self.assertEqual(self.engine.cached_prefix(branch), 994)
        # One that leaves within the first prompt's last 516 tokens resumes where
        # its last two passes began.
        early = first[:900] + list(range(9_000, 9_100))
        self.assertEqual(self.engine.cached_prefix(early), 483)

    def test_a_request_that_left_before_its_first_token_leaves_nothing(self) -> None:
        self.run_request("a", list(range(10)), prefilled=False)
        self.assertEqual(self.engine.claim("b", list(range(12))), 0)

    def test_with_every_slot_running_requests_wait_in_turn(self) -> None:
        self.engine.slots = [Slot()]

        async def go() -> int:
            await self.engine.acquire("r1", [1, 2])
            second = asyncio.create_task(self.engine.acquire("r2", [3, 4]))
            third = asyncio.create_task(self.engine.acquire("r3", [5, 6]))
            await asyncio.sleep(0)
            self.assertFalse(second.done() or third.done())
            self.assertEqual(self.engine.waiting[0][0], "r2")
            # The second leaves before a slot frees, so the third gets it.
            second.cancel()
            await asyncio.sleep(0)
            self.engine.release("r1", prefilled=True)
            return (await third)["id_slot"]

        self.assertEqual(asyncio.run(go()), 0)
        self.assertEqual(self.engine.slots[0].running, "r3")


if __name__ == "__main__":
    unittest.main()
