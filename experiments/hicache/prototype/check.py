from __future__ import annotations

import asyncio
import gc
import random
import unittest
from pathlib import Path

import httpx

from llm_nimbus.engines.sglang import HASH_SEED, extend_hash, prefix_hashes
from llm_nimbus.profile import Profile
from llm_nimbus.server.engines import Engine, Sglang
from llm_nimbus.server.upstream import Upstream

PROFILE = Profile.read(Path(__file__).resolve().parents[1] / "profile-D.json")
# For the engines' methods that never reach the engine.
UPSTREAM = Upstream("http://engine", http=httpx.AsyncClient(trust_env=False))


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

    def test_disabled_hicache_keeps_tiers_unallocated_and_matches_head(self) -> None:
        """With HiCache omitted or explicitly False, tiers is None and even an
        unexpected non-GPU event follows the unmodified GPU-only path."""
        for info in (
            {"page_size": 2},
            {"page_size": 2, "enable_hierarchical_cache": False},
        ):
            engine = Sglang(UPSTREAM)
            asyncio.run(engine.start(info))
            self.assertIsNone(engine.tiers)
            engine.apply(
                [
                    stored(1, None, (10, 11)),
                    stored(2, 1, (12, 13)),
                    {
                        "type": "BlockRemoved",
                        "block_hashes": [2],
                        "medium": "CPU_PINNED",
                    },
                ]
            )
            self.assertIsNone(engine.tiers)
            self.assertEqual(engine.cached_prefix([10, 11, 12, 13, 14]), 2)
        # Re-subscribing a populated mirror across HiCache toggles clears cleanly.
        reused = Sglang(UPSTREAM)
        asyncio.run(reused.start({"page_size": 2, "enable_hierarchical_cache": False}))
        reused.apply([stored(1, None, (10, 11))])
        self.assertEqual(reused.claim("r0", [10, 11, 12]), 2)
        asyncio.run(reused.start({"page_size": 2, "enable_hierarchical_cache": True}))
        self.assertIsNotNone(reused.tiers)
        self.assertEqual(reused.cached_prefix([10, 11, 12]), 0)
        self.assertEqual(reused.lost(), [("r0", 0)])
        reused.apply([stored(1, None, (10, 11))])
        self.assertEqual(reused.claim("r1", [10, 11, 12]), 2)
        asyncio.run(reused.start({"page_size": 2, "enable_hierarchical_cache": False}))
        self.assertIsNone(reused.tiers)
        self.assertEqual(reused.cached_prefix([10, 11, 12]), 0)
        self.assertEqual(reused.lost(), [("r1", 0)])

    def test_hicache_tracks_host_reuse_threshold_and_independent_tiers(self) -> None:
        """GPU removal keeps a CPU_PINNED prefix reusable when the host-only suffix
        reaches SGLang's 10-token load-back threshold, shrinks claims below it, and
        tracks DISK/EXTERNAL independently of CPU_PINNED."""
        engine = Sglang(UPSTREAM)
        asyncio.run(engine.start({"page_size": 1, "enable_hierarchical_cache": True}))
        # 9-token prefix on GPU + CPU_PINNED: below SGLang's 10-token reload threshold.
        p9 = tuple(range(100, 109))
        engine.apply(
            [
                run(1, None, p9),
                {**run(1, None, p9), "medium": "CPU_PINNED"},
            ]
        )
        self.assertEqual(engine.claim("short", [*p9, 999]), 9)
        engine.apply(
            [
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(1, 10)),
                    "medium": "GPU",
                }
            ]
        )
        self.assertEqual(engine.cached_prefix([*p9, 999]), 0)
        self.assertEqual(engine.lost(), [("short", 0)])

        # 10-token prefix on GPU + CPU_PINNED + DISK + EXTERNAL: survives GPU, DISK,
        # and EXTERNAL removal, but leaves reusable cache once CPU_PINNED is removed.
        p10 = tuple(range(200, 210))
        engine.apply(
            [
                run(101, None, p10),
                {**run(101, None, p10), "medium": "CPU_PINNED"},
                {**run(101, None, p10), "medium": "DISK"},
                {**run(101, None, p10), "medium": "EXTERNAL"},
            ]
        )
        self.assertEqual(engine.claim("long", [*p10, 999]), 10)
        engine.apply(
            [
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(101, 111)),
                    "medium": "GPU",
                }
            ]
        )
        self.assertEqual(engine.cached_prefix([*p10, 999]), 10)
        self.assertEqual(engine.lost(), [])
        # Removing DISK and EXTERNAL must not disturb the CPU_PINNED copy.
        engine.apply(
            [
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(101, 111)),
                    "medium": "DISK",
                },
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(101, 111)),
                    "medium": "EXTERNAL",
                },
            ]
        )
        self.assertEqual(engine.cached_prefix([*p10, 999]), 10)
        self.assertEqual(engine.lost(), [])
        # Re-adding EXTERNAL then removing CPU_PINNED drops reuse while EXTERNAL remains.
        engine.apply(
            [
                {**run(101, None, p10), "medium": "EXTERNAL"},
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(101, 111)),
                    "medium": "CPU_PINNED",
                },
            ]
        )
        self.assertEqual(engine.cached_prefix([*p10, 999]), 0)
        self.assertEqual(engine.lost(), [("long", 0)])
        engine.apply([{"type": "AllBlocksCleared"}])
        self.assertEqual(len(engine.tiers), 0)

    def test_hicache_gpu_promotion_shrinks_waiting_claim_below_threshold(self) -> None:
        """Promoting the prefix of a CPU-backed claim back to GPU leaves a host-only
        suffix below LOAD_BACK_TOKENS, so the waiting claim shrinks to the GPU prefix."""
        engine = Sglang(UPSTREAM)
        asyncio.run(engine.start({"page_size": 1, "enable_hierarchical_cache": True}))
        p19 = tuple(range(400, 419))
        engine.apply(
            [
                run(1, None, p19),
                {**run(1, None, p19), "medium": "CPU_PINNED"},
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(1, 20)),
                    "medium": "GPU",
                },
            ]
        )
        self.assertEqual(engine.claim("r", [*p19, 999]), 19)
        self.assertEqual(engine.lost(), [])
        # Another request promotes tokens 1..10 back to GPU; the 9-token host suffix
        # is below LOAD_BACK_TOKENS (10), so r now reuses only the 10 GPU tokens.
        engine.apply([run(1, None, p19[:10])])
        self.assertEqual(engine.cached_prefix([*p19, 999]), 10)
        self.assertEqual(engine.lost(), [("r", 10)])

    def test_hicache_gpu_events_apply_atomically_when_load_back_threshold_applies(
        self,
    ) -> None:
        """Attention-only HiCache with page_size < LOAD_BACK_TOKENS applies GPU
        events atomically in parts() so claims never suffer non-monotonic
        undercounts or mid-event yield gaps."""
        # Case 1: claim 11 GPU tokens, 1..10 backed on CPU; evict [11, 10, 1..9]
        # with PART_PAGES=2 -> must report 10, matching whole-event apply().
        p11 = tuple(range(500, 511))
        whole, parted = Sglang(UPSTREAM), Sglang(UPSTREAM)
        for engine in (whole, parted):
            asyncio.run(
                engine.start({"page_size": 1, "enable_hierarchical_cache": True})
            )
            engine.apply(
                [
                    run(1, None, p11),
                    {**run(1, None, p11[:10]), "medium": "CPU_PINNED"},
                ]
            )
            self.assertEqual(engine.claim("r", [*p11, 999]), 11)
        parted.PART_PAGES = 2
        evict = {
            "type": "BlockRemoved",
            "block_hashes": [11, 10, *range(1, 10)],
            "medium": "GPU",
        }
        whole.apply([evict])
        parts = parted.parts(evict)
        self.assertEqual(len(parts), 1)
        for part, run_end in parts:
            parted.apply_event(part, run_end=run_end)
        self.assertEqual(whole.cached_prefix([*p11, 999]), 10)
        self.assertEqual(parted.cached_prefix([*p11, 999]), 10)
        self.assertEqual(whole.lost(), [("r", 10)])
        self.assertEqual(parted.lost(), [("r", 10)])

        # Case 2: 1,025-page GPU+CPU run with a 9-token claim; removing all GPU
        # pages reports lost() immediately with no mid-event yield window.
        short = Sglang(UPSTREAM)
        asyncio.run(short.start({"page_size": 1, "enable_hierarchical_cache": True}))
        p1025 = tuple(range(1_000, 1_000 + Sglang.PART_PAGES + 1))
        short.apply(
            [
                run(1, None, p1025),
                {**run(1, None, p1025), "medium": "CPU_PINNED"},
            ]
        )
        self.assertEqual(short.claim("r9", [*p1025[:9], 999]), 9)
        evict_all = {
            "type": "BlockRemoved",
            "block_hashes": list(range(1, len(p1025) + 1)),
            "medium": "GPU",
        }
        parts = short.parts(evict_all)
        self.assertEqual(len(parts), 1)
        short.apply_event(parts[0][0], run_end=parts[0][1])
        self.assertEqual(short.cached_prefix([*p1025[:9], 999]), 0)
        self.assertEqual(short.lost(), [("r9", 0)])

    def test_hicache_split_coalesced_cpu_eviction_reports_lost_before_yield(
        self,
    ) -> None:
        """Forward slicing keeps coalesced child-before-parent BlockRemoved
        ([1025, 1..1024]) in wire order, removing the leaf claim in part 0 so
        lost() is reported before follow() yields."""
        engine = Sglang(UPSTREAM)
        asyncio.run(engine.start({"page_size": 1, "enable_hierarchical_cache": True}))
        p1025 = tuple(range(2_000, 2_000 + Sglang.PART_PAGES + 1))
        engine.apply(
            [
                run(1, None, p1025),
                {**run(1, None, p1025), "medium": "CPU_PINNED"},
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(1, len(p1025) + 1)),
                    "medium": "GPU",
                },
            ]
        )
        self.assertEqual(engine.claim("r", [*p1025, 999]), len(p1025))
        evict_cpu = {
            "type": "BlockRemoved",
            "block_hashes": [len(p1025), *range(1, len(p1025))],
            "medium": "CPU_PINNED",
        }
        parts = engine.parts(evict_cpu)
        self.assertEqual(len(parts), 2)
        engine.apply_event(parts[0][0], run_end=parts[0][1])
        self.assertEqual(engine.cached_prefix([*p1025, 999]), 0)
        self.assertEqual(engine.lost(), [("r", 0)])
        engine.apply_event(parts[1][0], run_end=parts[1][1])
        self.assertEqual(engine.host_pages, 0)
        self.assertEqual(engine.lost(), [])

    def test_hicache_hybrid_split_gpu_demotion_preserves_host_lru_order(
        self,
    ) -> None:
        """Forward slicing of a coalesced hybrid BlockRemoved(GPU) naming A
        (1 page) then B (1,024 pages) preserves B as more recent in host_states,
        matching whole-event apply()."""
        info = {
            "page_size": 1,
            "uses_mamba_radix_cache": True,
            "enable_hierarchical_cache": True,
            "hicache_ratio": 1.0,
            "hicache_size": 0,
            "hicache_host_memory_fraction": None,
            "internal_states": [{"max_mamba_cache_size": 2}],
        }
        a_tok = (10,)
        b_tok = tuple(range(1_000, 1_000 + Sglang.PART_PAGES))
        c_tok = (20,)
        whole, parted = Sglang(UPSTREAM), Sglang(UPSTREAM)
        for engine in (whole, parted):
            asyncio.run(engine.start(info))
            engine.apply(
                [
                    run(1, None, a_tok),
                    {**run(1, None, a_tok), "medium": "CPU_PINNED"},
                    run(100, None, b_tok),
                    {**run(100, None, b_tok), "medium": "CPU_PINNED"},
                ]
            )
        evict = {
            "type": "BlockRemoved",
            "block_hashes": [1, *range(100, 100 + Sglang.PART_PAGES)],
            "medium": "GPU",
        }
        whole.apply([evict])
        parts = parted.parts(evict)
        self.assertEqual(len(parts), 2)
        for part, run_end in parts:
            parted.apply_event(part, run_end=run_end)
        self.assertEqual(list(parted.host_states), list(whole.host_states))
        # Overflow host_states (capacity 2) with C: both evict A and keep B.
        for engine in (whole, parted):
            engine.apply(
                [
                    run(5_000, None, c_tok),
                    {**run(5_000, None, c_tok), "medium": "CPU_PINNED"},
                ]
            )
        self.assertEqual(whole.cached_prefix([*a_tok, 999]), 0)
        self.assertEqual(parted.cached_prefix([*a_tok, 999]), 0)
        self.assertEqual(whole.cached_prefix([*b_tok, 999]), len(b_tok))
        self.assertEqual(parted.cached_prefix([*b_tok, 999]), len(b_tok))

    def test_hicache_buffer_only_does_not_credit_cpu_staging_as_cache(self) -> None:
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "enable_hierarchical_cache": True,
                    "hicache_host_memory_mode": "buffer_only",
                }
            )
        )
        p12 = tuple(range(300, 312))
        engine.apply(
            [
                run(1, None, p12),
                {**run(1, None, p12), "medium": "CPU_PINNED"},
                {
                    "type": "BlockRemoved",
                    "block_hashes": list(range(1, 13)),
                    "medium": "GPU",
                },
            ]
        )
        self.assertEqual(engine.cached_prefix([*p12, 999]), 0)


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

    def test_hicache_separates_gpu_and_host_state_pools_and_guards_sizing(self) -> None:
        base = {
            "page_size": 1,
            "uses_mamba_radix_cache": True,
            "enable_hierarchical_cache": True,
            "hicache_ratio": 4.0,
            "hicache_size": 0,
            "hicache_host_memory_fraction": None,
            "hicache_host_memory_mode": "cache",
            "internal_states": [{"max_mamba_cache_size": 2}],
        }
        engine = Sglang(UPSTREAM)
        with self.assertLogs("nimbus", "INFO"):
            asyncio.run(engine.start(base))
        self.assertEqual(engine.state_capacity, 2)
        self.assertEqual(engine.host_state_capacity, 8)
        self.assertEqual(engine.warnings(base, PROFILE), [])

        # GPU-only states (e.g. write_through_selective) cannot borrow host slots.
        engine.apply(
            [
                run(1, None, (1, 2)),
                run(11, None, (3, 4)),
                run(21, None, (5, 6)),
            ]
        )
        self.assertEqual(engine.cached_prefix([1, 2, 9]), 0)
        self.assertEqual(engine.cached_prefix([3, 4, 9]), 2)
        self.assertEqual(engine.cached_prefix([5, 6, 9]), 2)

        # Confirmed host backup survives GPU eviction and acquire() refreshes it cleanly.
        engine.apply(
            [
                {**run(11, None, (3, 4)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [11, 12], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.cached_prefix([3, 4, 9]), 2)
        asyncio.run(engine.acquire("req-host", [3, 4, 9]))
        # Explicit --hicache-size or auto-sizing fraction falls back to GPU slots + warns.
        for ambiguous in (
            {**base, "hicache_size": 64},
            {**base, "hicache_host_memory_fraction": 0.8},
        ):
            fb = Sglang(UPSTREAM)
            asyncio.run(fb.start(ambiguous))
            self.assertEqual(fb.state_capacity, 2)
            self.assertEqual(fb.host_state_capacity, 0)
            self.assertEqual(len(fb.warnings(ambiguous, PROFILE)), 1)
        # buffer_only never expands host state capacity and needs no sizing warning.
        buf = Sglang(UPSTREAM)
        buf_info = {**base, "hicache_host_memory_mode": "buffer_only"}
        asyncio.run(buf.start(buf_info))
        self.assertEqual(buf.host_state_capacity, 0)
        self.assertEqual(buf.warnings(buf_info, PROFILE), [])

    def test_hicache_split_prefix_kv_transfer_never_invents_mamba_checkpoint(
        self,
    ) -> None:
        """On a hybrid model (e.g. GLM-5.3-Flash, page_size=256), backing up or
        loading back a split internal KV prefix [A] from [A, B] must not invent a
        recurrent checkpoint at A."""
        engine = Sglang(UPSTREAM)
        info = {
            "page_size": 256,
            "uses_mamba_radix_cache": True,
            "enable_hierarchical_cache": True,
            "hicache_ratio": 4.0,
            "hicache_size": 0,
            "hicache_host_memory_fraction": None,
            "internal_states": [{"max_mamba_cache_size": 4}],
        }
        asyncio.run(engine.start(info))
        page_a = list(range(256))
        page_b = list(range(256, 512))
        # Fresh GPU prefill stores [A, B] with one recurrent checkpoint at B.
        engine.apply(
            [
                {
                    "type": "BlockStored",
                    "block_hashes": [1, 2],
                    "parent_block_hash": None,
                    "token_ids": page_a + page_b,
                    "block_size": 256,
                    "medium": "GPU",
                }
            ]
        )
        self.assertEqual(engine.cached_prefix([*page_a, 999]), 0)
        self.assertEqual(engine.cached_prefix([*page_a, *page_b, 999]), 512)
        # Node splits after A; CPU backup arrives for [A] and [B] separately, then
        # GPU evicts both, then GPU loads back [A] and [B] separately.
        engine.apply(
            [
                {
                    "type": "BlockStored",
                    "block_hashes": [1],
                    "parent_block_hash": None,
                    "token_ids": page_a,
                    "block_size": 256,
                    "medium": "CPU_PINNED",
                },
                {
                    "type": "BlockStored",
                    "block_hashes": [2],
                    "parent_block_hash": 1,
                    "token_ids": page_b,
                    "block_size": 256,
                    "medium": "CPU_PINNED",
                },
                {"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.cached_prefix([*page_a, 999]), 0)
        self.assertEqual(engine.cached_prefix([*page_a, *page_b, 999]), 512)
        engine.apply(
            [
                {
                    "type": "BlockStored",
                    "block_hashes": [1],
                    "parent_block_hash": None,
                    "token_ids": page_a,
                    "block_size": 256,
                    "medium": "GPU",
                },
                {
                    "type": "BlockStored",
                    "block_hashes": [2],
                    "parent_block_hash": 1,
                    "token_ids": page_b,
                    "block_size": 256,
                    "medium": "GPU",
                },
            ]
        )
        self.assertEqual(engine.cached_prefix([*page_a, 999]), 0)
        self.assertEqual(engine.cached_prefix([*page_a, *page_b, 999]), 512)

    def test_hicache_host_state_lru_evicts_host_only_before_gpu_resident(self) -> None:
        """When the host Mamba pool overflows, SGLang skips GPU-resident nodes and
        evicts the oldest host-only state first."""
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "uses_mamba_radix_cache": True,
                    "enable_hierarchical_cache": True,
                    "hicache_ratio": 1.0,
                    "hicache_size": 0,
                    "hicache_host_memory_fraction": None,
                    "internal_states": [{"max_mamba_cache_size": 2}],
                }
            )
        )
        # Store A and B on GPU + CPU, then evict B from GPU: A is older but GPU-resident,
        # while B is newer and host-only.
        engine.apply(
            [
                run(1, None, (1, 2)),
                {**run(1, None, (1, 2)), "medium": "CPU_PINNED"},
                run(11, None, (3, 4)),
                {**run(11, None, (3, 4)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [11, 12], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.claim("rb", [3, 4, 9]), 2)
        # Backing up C overflows host_states (capacity 2): host-only B is evicted, not A.
        engine.apply(
            [
                run(21, None, (5, 6)),
                {**run(21, None, (5, 6)), "medium": "CPU_PINNED"},
            ]
        )
        self.assertEqual(engine.cached_prefix([3, 4, 9]), 0)
        self.assertEqual(engine.lost(), [("rb", 0)])
        self.assertEqual(engine.cached_prefix([1, 2, 9]), 2)
        self.assertEqual(engine.cached_prefix([5, 6, 9]), 2)
        # A kept its host backup, so it still survives a subsequent GPU eviction.
        engine.apply(
            [{"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"}]
        )
        self.assertEqual(engine.cached_prefix([1, 2, 9]), 2)

    def test_hicache_gpu_demotion_orders_host_lru_by_demotion_time(self) -> None:
        """SGLang inserts a backed checkpoint into host_lru at MRU when it leaves
        GPU (components/mamba.py:362-369): backing up A, B, C then demoting C, B, A
        must make C oldest and A newest in host_states."""
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "uses_mamba_radix_cache": True,
                    "enable_hierarchical_cache": True,
                    "hicache_ratio": 1.0,
                    "hicache_size": 0,
                    "hicache_host_memory_fraction": None,
                    "internal_states": [{"max_mamba_cache_size": 3}],
                }
            )
        )
        # Back up A, B, C in that order.
        engine.apply(
            [
                run(1, None, (1, 2)),
                {**run(1, None, (1, 2)), "medium": "CPU_PINNED"},
                run(11, None, (3, 4)),
                {**run(11, None, (3, 4)), "medium": "CPU_PINNED"},
                run(21, None, (5, 6)),
                {**run(21, None, (5, 6)), "medium": "CPU_PINNED"},
            ]
        )
        # Demote in reverse order: C, then B, then A.
        engine.apply(
            [
                {"type": "BlockRemoved", "block_hashes": [21, 22], "medium": "GPU"},
                {"type": "BlockRemoved", "block_hashes": [11, 12], "medium": "GPU"},
                {"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.claim("rc", [5, 6, 9]), 2)
        # Back up D and E (host capacity 3): evicts C then B, keeping A, D, E.
        engine.apply(
            [
                run(31, None, (7, 8)),
                {**run(31, None, (7, 8)), "medium": "CPU_PINNED"},
                run(41, None, (9, 10)),
                {**run(41, None, (9, 10)), "medium": "CPU_PINNED"},
            ]
        )
        self.assertEqual(engine.cached_prefix([5, 6, 9]), 0)
        self.assertEqual(engine.cached_prefix([3, 4, 9]), 0)
        self.assertEqual(engine.cached_prefix([1, 2, 9]), 2)
        self.assertEqual(engine.lost(), [("rc", 0)])

    def test_hicache_reconfiguring_host_capacity_to_zero_invalidates_host_states(
        self,
    ) -> None:
        """Reconfiguring a populated hybrid mirror into GPU-only fallback (e.g.
        explicit hicache_size) must drop stale host_states and shrink waiting claims."""
        base = {
            "page_size": 1,
            "uses_mamba_radix_cache": True,
            "enable_hierarchical_cache": True,
            "hicache_ratio": 4.0,
            "hicache_size": 0,
            "hicache_host_memory_fraction": None,
            "internal_states": [{"max_mamba_cache_size": 2}],
        }
        engine = Sglang(UPSTREAM)
        asyncio.run(engine.start(base))
        engine.apply(
            [
                run(1, None, (1, 2)),
                {**run(1, None, (1, 2)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.claim("rh", [1, 2, 9]), 2)
        # Reconfigure with explicit hicache_size -> host_state_capacity becomes 0.
        asyncio.run(engine.start({**base, "hicache_size": 64}))
        self.assertEqual(engine.host_state_capacity, 0)
        self.assertEqual(engine.cached_prefix([1, 2, 9]), 0)
        self.assertEqual(engine.lost(), [("rh", 0)])

    def test_hicache_sizing_fallback_restores_checkpoint_on_gpu_reload(self) -> None:
        """Under GPU-only sizing fallback (explicit hicache_size), a backed-up
        checkpoint gives 0 reuse while host-only, restores GPU credit when
        reloaded to GPU, and still never invents a checkpoint on a split prefix."""
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "uses_mamba_radix_cache": True,
                    "enable_hierarchical_cache": True,
                    "hicache_size": 64,
                    "hicache_ratio": 2.0,
                    "hicache_host_memory_fraction": None,
                    "internal_states": [{"max_mamba_cache_size": 4}],
                }
            )
        )
        self.assertEqual(engine.host_state_capacity, 0)
        # Store [1, 2] on GPU (checkpoint at 2 only), back up to CPU, evict GPU.
        engine.apply(
            [
                run(1, None, (10, 11)),
                {**run(1, None, (10, 11)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 0)
        # Reload split prefix [1] then checkpoint [2] back to GPU.
        engine.apply([run(1, None, (10,))])
        self.assertEqual(engine.cached_prefix([10, 99]), 0)
        engine.apply([run(2, 1, (11,))])
        self.assertEqual(engine.cached_prefix([10, 99]), 0)
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 2)

    def test_hicache_gpu_evicted_unbacked_state_never_resurrects_on_reload(
        self,
    ) -> None:
        """If A's GPU recurrent state is evicted before CPU KV backup arrives,
        A has no host Mamba backup; later evicting and reloading A's KV must not
        resurrect A or displace B."""
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "uses_mamba_radix_cache": True,
                    "enable_hierarchical_cache": True,
                    "hicache_ratio": 2.0,
                    "hicache_size": 0,
                    "hicache_host_memory_fraction": None,
                    "internal_states": [{"max_mamba_cache_size": 1}],
                }
            )
        )
        # A then B with 1 GPU state slot -> B evicts A's GPU state before backup.
        engine.apply([run(1, None, (10, 11)), run(11, None, (20, 21))])
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 0)
        self.assertEqual(engine.cached_prefix([20, 21, 99]), 2)
        # CPU KV backup of A arrives after A lost its state, then A leaves and reloads GPU KV.
        engine.apply(
            [
                {**run(1, None, (10, 11)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [1, 2], "medium": "GPU"},
                run(1, None, (10, 11)),
            ]
        )
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 0)
        self.assertEqual(engine.cached_prefix([20, 21, 99]), 2)

    def test_hicache_coalesced_cpu_backup_preserves_intermediate_checkpoints(
        self,
    ) -> None:
        """SGLang coalesces consecutive GPU runs into one CPU_PINNED BlockStored; all
        known checkpoints along the coalesced run enter host_states, without inventing
        checkpoints on non-checkpoint pages."""
        engine = Sglang(UPSTREAM)
        asyncio.run(
            engine.start(
                {
                    "page_size": 1,
                    "uses_mamba_radix_cache": True,
                    "enable_hierarchical_cache": True,
                    "hicache_ratio": 4.0,
                    "hicache_size": 0,
                    "hicache_host_memory_fraction": None,
                    "internal_states": [{"max_mamba_cache_size": 4}],
                }
            )
        )
        # Two GPU runs create checkpoints at pages 2 and 4 (not 1 or 3).
        engine.apply([run(1, None, (10, 11)), run(3, 2, (12, 13))])
        # SGLang publishes a single coalesced CPU_PINNED backup covering pages 1..4,
        # followed by GPU eviction of all four pages.
        engine.apply(
            [
                {**run(1, None, (10, 11, 12, 13)), "medium": "CPU_PINNED"},
                {"type": "BlockRemoved", "block_hashes": [1, 2, 3, 4], "medium": "GPU"},
            ]
        )
        self.assertEqual(engine.cached_prefix([10, 99]), 0)
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 2)
        self.assertEqual(engine.cached_prefix([10, 11, 12, 99]), 2)
        self.assertEqual(engine.cached_prefix([10, 11, 12, 13, 99]), 4)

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


if __name__ == "__main__":
    unittest.main()
