"""SGLang's parts that do no I/O, for any host in front of an SGLang engine: the
profile its configuration reads back into, the checks its contract needs, and the
mirror of its KV cache, which the events it publishes feed (sglang_events.py).
Needs numpy, the sglang extra.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, overload

import numpy as np

from llm_nimbus.profile import Profile

# The router's logger still, whose tests read these messages.
log = logging.getLogger("nimbus")


def read_back(info: Mapping[str, Any], profile: Profile) -> Profile:
    """KV capacity, the running-request cap, the prompt cap, the chunk size, the
    KV page, whether it mixes decodes into prefill passes, and the decode steps
    it runs ahead of the router: two under the overlap scheduler, on unless
    disabled, which forms each step while the one before it runs, and one
    without it, as the engine reports them; a pool or context smaller than the
    profile's is taken as is, since planning past it would make the engine
    retract."""
    changes: dict[str, Any] = {}
    pool = info.get("max_total_num_tokens")
    if pool is not None and pool < profile.kv_capacity_tokens:
        changes["kv_capacity_tokens"] = int(pool)
    # The flag, unless SGLang reports the cap its scheduler settled on, which
    # the KV pool or a hybrid model's state slots can set below it.
    cap = info.get("max_running_requests")
    states = info.get("internal_states") or [{}]
    cap = states[0].get("effective_max_running_requests_per_dp", cap)
    if cap is not None:
        changes["max_running_requests"] = int(cap)
    context = info.get("context_len", info.get("max_req_input_len"))
    if context is not None and context < profile.context_tokens:
        changes["context_tokens"] = int(context)
    chunk = info.get("chunked_prefill_size")
    if chunk is not None and chunk > 0 and chunk != profile.chunk_size_tokens:
        changes["chunk_size_tokens"] = int(chunk)
    page = int(info.get("page_size") or 1)
    if page != profile.page_size:
        changes["page_size"] = page
    mixed = bool(info.get("enable_mixed_chunk"))
    if mixed != profile.mixed_batches:
        changes["mixed_batches"] = mixed
    ahead = 1 if info.get("disable_overlap_schedule") else 2
    if ahead != profile.steps_ahead:
        changes["steps_ahead"] = ahead
    # SGLang takes prompts in the order sent and splits none.
    if profile.slot_order or profile.tail_tokens:
        changes.update(slot_order=False, tail_tokens=())
    return replace(profile, **changes) if changes else profile


def problems(info: Mapping[str, Any]) -> list[str]:
    """The router decides at decode steps and times every token, so the engine
    must stream every token."""
    interval = info.get("stream_interval")
    if interval not in (None, 1):
        return [f"stream_interval is {interval}; the router needs every token"]
    return []


def formats_replies(info: Mapping[str, Any]) -> bool:
    """Whether the engine's chat endpoint holds a reply to the JSON a request's
    response_format asks for, json_object or json_schema: it turns the format into
    grammar-guided decoding, which needs a grammar backend, xgrammar unless the
    engine was launched with another, and none with `--grammar-backend none`. With
    the model's reasoning parser it holds only the answer to the format, and
    leaves the reasoning free."""
    backend = info.get("grammar_backend")
    return isinstance(backend, str) and backend not in ("", "none")


def warnings(info: Mapping[str, Any], profile: Profile) -> list[str]:
    """A prefill batch cap below the context splits a planned batch."""
    warnings = []
    cap = info.get("max_prefill_tokens")
    if cap is not None and cap < profile.context_tokens:
        warnings.append(
            f"max_prefill_tokens {cap} is below the context "
            f"{profile.context_tokens}; a planned batch above it splits into "
            "consecutive prefill batches"
        )
    return warnings


# Prefix hashes. The mirror of SGLang's cache keys each page by a 64-bit rolling
# hash of every token from the prompt's start to the page's end: it extends a
# parent's hash page by page as events arrive (extend_hash), and computes a whole
# prompt's at once with numpy (prefix_hashes), so finding a prompt's cached prefix
# takes a few array passes rather than a lookup per page. Both wrap modulo 2**64.
HASH_MULTIPLIER = 0x9E3779B97F4A7C15
HASH_INVERSE = pow(HASH_MULTIPLIER, -1, 1 << 64)
HASH_SEED = 0x243F6A8885A308D3
HASH_MASK = (1 << 64) - 1


def extend_hash(value: int, tokens: Iterable[int]) -> int:
    """The hash of a prefix whose hash is value followed by the tokens."""
    for token in tokens:
        value = (value * HASH_MULTIPLIER + token + 1) & HASH_MASK
    return value


@dataclass(frozen=True, slots=True, eq=False)
class PromptIds(Sequence[int]):
    """An encoded prompt and its prefix hashes, shared by the tokenizer and
    the mirror. A claim can keep the hashes without keeping the tokens."""

    tokens: np.ndarray
    hashes: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.tokens.flags.writeable = False
        if self.hashes is not None:
            self.hashes.flags.writeable = False

    def __len__(self) -> int:
        return len(self.tokens)

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> list[int]: ...

    def __getitem__(self, index: int | slice) -> int | list[int]:
        return self.tokens[index].tolist()

    def __iter__(self) -> Iterator[int]:
        return map(int, self.tokens)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return (
            np.array(self.tokens, dtype=dtype, copy=True)
            if copy
            else np.asarray(self.tokens, dtype=dtype)
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (PromptIds, list, tuple)):
            return np.array_equal(self.tokens, other)
        return NotImplemented


def prefix_hashes(ids: Sequence[int], seed: int = HASH_SEED) -> np.ndarray:
    """The hash of each of a prompt's prefixes, of one token, two, and so on: entry
    k is extend_hash(seed, ids[: k + 1])."""
    if isinstance(ids, PromptIds) and ids.hashes is not None and seed == HASH_SEED:
        return ids.hashes
    tokens = np.asarray(ids, dtype=np.uint64) + np.uint64(1)
    if not len(tokens):
        return tokens
    # After k tokens the hash is SEED m^k + sum over i < k of t_i m^(k-1-i), which
    # is m^(k-1) times a running sum of t_i m^-i.
    powers = np.full(len(tokens) + 1, HASH_MULTIPLIER, dtype=np.uint64)
    powers[0] = 1
    np.cumprod(powers, out=powers)
    inverses = np.full(len(tokens), HASH_INVERSE, dtype=np.uint64)
    inverses[0] = 1
    np.cumprod(inverses, out=inverses)
    sums = np.cumsum(tokens * inverses, dtype=np.uint64)
    return np.uint64(seed) * powers[1:] + powers[:-1] * sums


class ShardedDict:
    """A dict of int keys split by their low bits into many dicts. A dict copies
    every entry when it grows or sheds deleted ones, while the event loop waits:
    tens of milliseconds at the millions of entries the mirror holds at page size
    one, under the churn of the engine's stores and evictions. A shard holds a
    small share of them."""

    __slots__ = ("shards",)
    MASK = 63

    def __init__(self) -> None:
        self.shards: list[dict[int, int]] = [{} for _ in range(self.MASK + 1)]

    def get(self, key: int, default: int | None = None) -> int | None:
        return self.shards[key & self.MASK].get(key, default)

    def __getitem__(self, key: int) -> int:
        return self.shards[key & self.MASK][key]

    def __contains__(self, key: int) -> bool:
        return key in self.shards[key & self.MASK]

    def __len__(self) -> int:
        return sum(len(shard) for shard in self.shards)

    def clear(self) -> None:
        for shard in self.shards:
            shard.clear()


@dataclass(slots=True)
class Claim:
    """A waiting request's cached prefix in SGLang's mirror: its prompt's prefix
    hashes and length, the prefix it counts on, and the page that prefix ends at."""

    hashes: np.ndarray
    length: int
    cached: int
    page: int


def _block_hashes(event: Mapping[str, Any]) -> list[int]:
    pages = event["block_hashes"]
    if not isinstance(pages, list) or any(type(page) is not int for page in pages):
        raise ValueError("invalid block_hashes")
    return pages


def _stored_blocks(event: Mapping[str, Any]) -> tuple[list[int], list[int], int]:
    """Check the whole run before splitting it or installing even one page."""
    pages = _block_hashes(event)
    parent = event.get("parent_block_hash")
    if parent is not None and type(parent) is not int:
        raise ValueError("invalid parent_block_hash")
    size, tokens = event["block_size"], event["token_ids"]
    if type(size) is not int or size <= 0:
        raise ValueError("invalid block_size")
    if (
        not isinstance(tokens, list)
        or len(tokens) != len(pages) * size
        or any(type(token) is not int or token < 0 for token in tokens)
    ):
        raise ValueError("invalid token_ids")
    return pages, tokens, size


class CacheMirror:
    """A mirror of an SGLang engine's KV cache, page by page, from the events it
    publishes, and of the cached prefix each waiting request counts on.

    The events report every page of KV the engine stores or evicts. A model of
    attention alone resumes a prompt from any page it holds. A hybrid model, whose
    recurrent layers carry a state rather than a page per token, resumes only where
    the engine saved that state: at the end of a node of its prefix tree, which
    every run of pages it stores ends at, and the engine keeps few such states and
    evicts them without an event. So for a hybrid model the mirror counts reuse up
    to the newest state points alone, as many as the engine holds states, in the
    order the engine stored or matched them; a waiting request whose state point
    leaves that set counts on less, which lost() reports."""

    # A long run of pages is applied in parts of PART_PAGES (parts), so that no
    # single step of applying it takes long.
    PART_PAGES = 1_024

    def __init__(self) -> None:
        # By the engine's page hash, each stored page's prefix hash; and by prefix
        # hash, the page. At page size one the mirror holds an entry per cached
        # token, so it holds only ints, which the garbage collector never walks: a
        # full collection walks every object it tracks while the event loop waits.
        self.hashes = ShardedDict()
        self.pages = ShardedDict()
        self.page_size = 1
        # For a hybrid model, which counts reuse at state points alone: the last page
        # of each run the engine stored, least recently stored or matched first,
        # and how many the engine holds states for.
        self.states_only = False
        self.states: OrderedDict[int, None] = OrderedDict()
        self.state_capacity = 0
        # Waiting requests' claims, the requests whose claims end at each page, and
        # the claims that shrank since lost() last reported.
        self.claims: dict[str, Claim] = {}
        self.resting: dict[int, set[str]] = {}
        self.shrunk: dict[str, int] = {}
        # Called, where lost caches are learned of as they happen rather than at a
        # dispatch, once lost() has some to report.
        self.on_lost: Callable[[], None] | None = None

    def recurrent_model(self, info: Mapping[str, Any]) -> None:
        """Count reuse up to state points alone, as many as the engine's state
        slots, which also hold the running requests' states: so at most as many as
        the engine still has."""
        states = (info.get("internal_states") or [{}])[0]
        slots = int(
            states.get("max_mamba_cache_size") or info.get("max_mamba_cache_size") or 0
        )
        self.state_capacity = slots
        self.states_only = True
        if slots:
            log.info(
                "a hybrid model resumes a prompt only where the engine saved a "
                "recurrent state, so the cache mirror counts reuse up to the newest "
                "%d state points",
                slots,
            )
        else:
            log.warning(
                "the engine reports no recurrent state slots for its hybrid model, so "
                "plans assume nothing is cached"
            )

    def parts(self, event: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], bool]]:
        """The event, or a long run of its pages in parts of PART_PAGES that apply as
        it would whole: each stored part hangs under the last page of the part
        before, and only the last part ends at the run's recurrent state. Each part
        comes with whether it ends the run."""
        kind = event["type"]
        if kind == "BlockStored":
            pages, tokens, size = _stored_blocks(event)
        elif kind == "BlockRemoved":
            pages = _block_hashes(event)
        else:
            return [(event, True)]
        if len(pages) <= self.PART_PAGES:
            return [(event, True)]
        step = self.PART_PAGES
        starts = range(0, len(pages), step)
        if kind == "BlockRemoved":
            return [
                ({**event, "block_hashes": pages[at : at + step]}, True)
                for at in starts
            ]
        return [
            (
                {
                    **event,
                    "block_hashes": pages[at : at + step],
                    "parent_block_hash": (
                        event.get("parent_block_hash") if at == 0 else pages[at - 1]
                    ),
                    "token_ids": tokens[at * size : (at + step) * size],
                    "block_size": size,
                },
                at + step >= len(pages),
            )
            for at in starts
        ]

    def apply(self, events: Iterable[Mapping[str, Any]]) -> None:
        """Mirror a batch of events (apply_event)."""
        for event in events:
            self.apply_event(event)
        self.report_lost()

    def apply_event(self, event: Mapping[str, Any], run_end: bool = True) -> int:
        """Mirror one event, and return how many pages it names: a stored page
        joins under its parent, a removed page leaves the mirror, and a clear
        empties it. A stored event that is a part of a longer run (parts) ends it
        only if run_end."""
        kind = event.get("type")
        if kind == "BlockStored":
            return self.store(event, run_end)
        if kind == "BlockRemoved":
            return self.remove(event)
        if kind == "AllBlocksCleared":
            self.clear()
        return 0

    def store(self, event: Mapping[str, Any], run_end: bool = True) -> int:
        """Stored pages, each extending its parent's prefix hash; the last of the run
        is a state point, where the engine saved a recurrent state with them, unless
        the event is a part of a run that goes on. A run under a parent the mirror
        never saw cannot be placed."""
        pages, tokens, size = _stored_blocks(event)
        parent = event.get("parent_block_hash")
        value = HASH_SEED if parent is None else self.hashes.get(parent)
        if value is None or not pages:
            return len(pages)
        mask = ShardedDict.MASK
        hashes, by_hash = self.hashes.shards, self.pages.shards
        for index, page in enumerate(pages):
            shard = page & mask
            known = hashes[shard].get(page)
            if known is not None:
                value = known
            else:
                if size == 1:
                    value = (value * HASH_MULTIPLIER + tokens[index] + 1) & HASH_MASK
                else:
                    value = extend_hash(
                        value, tokens[index * size : (index + 1) * size]
                    )
                hashes[shard][page] = value
                by_hash[value & mask][value] = page
        if self.states_only and run_end:
            self.save_state(pages[-1])
        return len(pages)

    def remove(self, event: Mapping[str, Any]) -> int:
        """Removed pages, which leave the mirror; a waiting request whose claim ends
        at one is estimated again."""
        pages = _block_hashes(event)
        mask = ShardedDict.MASK
        hashes, by_hash = self.hashes.shards, self.pages.shards
        for page in pages:
            shard = page & mask
            value = hashes[shard].pop(page, None)
            if value is None:
                continue
            if by_hash[value & mask].get(value) == page:
                del by_hash[value & mask][value]
            self.states.pop(page, None)
            if page in self.resting:
                self.unrest(page)
        return len(pages)

    def save_state(self, page: int) -> None:
        """The engine saved a recurrent state at the page, or matched one there: the
        newest state point, beyond which the oldest no longer counts."""
        self.states[page] = None
        self.states.move_to_end(page)
        while len(self.states) > self.state_capacity:
            old, _ = self.states.popitem(last=False)
            if old in self.resting:
                self.unrest(old)

    def clear(self) -> None:
        """Empty the mirror: every waiting request counts on nothing cached."""
        self.hashes.clear()
        self.pages.clear()
        self.states.clear()
        self.resting.clear()
        for request_id, claim in self.claims.items():
            if claim.cached:
                self.shrunk[request_id] = 0
        self.claims.clear()

    def unrest(self, page: int) -> None:
        """Estimate again each waiting request whose claim ends at the page, which no
        longer holds as the claim counted on; an estimate only ever falls."""
        for request_id in self.resting.pop(page, ()):
            claim = self.claims.get(request_id)
            if claim is None:
                continue
            cached, end = self.estimate(claim.hashes, claim.length)
            if cached < claim.cached:
                claim.cached = cached
                self.shrunk[request_id] = cached
            if end is None:
                del self.claims[request_id]
            else:
                claim.page = end
                self.resting.setdefault(end, set()).add(request_id)

    def report_lost(self) -> None:
        """Tell the server of claims that shrank, so the router replans them before
        its next decision rather than at the next dispatch."""
        if self.shrunk and self.on_lost is not None:
            self.on_lost()

    def cached_prefix(
        self, ids: Sequence[int], prompt_tokens: int | None = None
    ) -> int:
        """The reusable prefix, given the whole prompt or just its leading ids."""
        length = len(ids) if prompt_tokens is None else prompt_tokens
        return self.estimate(prefix_hashes(ids), length)[0]

    def estimate(self, hashes: np.ndarray, length: int) -> tuple[int, int | None]:
        """The leading tokens of a prompt, given its prefix hashes, that a prefill
        reuses, and the page they end at: whole pages within all but the last
        token, which a prefill always computes. A hybrid model reuses up to the
        deepest state point the mirror counts on; another, up to its deepest page
        held."""
        size = self.page_size
        if len(hashes) > length:
            raise ValueError("prefix_ids cannot exceed prompt_tokens")
        whole = min(length - 1, len(hashes)) // size
        if whole <= 0:
            return 0, None
        ends = hashes[size - 1 : whole * size : size]
        if self.states_only:
            return self.deepest_state(ends)
        pages = self.deepest(ends)
        if not pages:
            return 0, None
        return pages * size, self.pages[int(ends[pages - 1])]

    def deepest(self, ends: np.ndarray) -> int:
        """How many of the leading pages the mirror holds, by bisection: the engine
        holds every page's parent."""
        low, high = 0, len(ends)
        while low < high:
            middle = (low + high + 1) // 2
            if self.pages.get(int(ends[middle - 1])) is not None:
                low = middle
            else:
                high = middle - 1
        return low

    def deepest_state(self, ends: np.ndarray) -> tuple[int, int | None]:
        """The prompt's tokens up to the deepest state point it reaches, and that
        point."""
        if not self.states:
            return 0, None
        points = list(self.states)
        values = np.fromiter(
            (self.hashes[page] for page in points), dtype=np.uint64, count=len(points)
        )
        order = np.argsort(values)
        ordered = values[order]
        at = np.searchsorted(ordered, ends)
        at[at == len(ordered)] = 0
        hits = np.flatnonzero(ordered[at] == ends)
        if not hits.size:
            return 0, None
        last = int(hits[-1])
        return (last + 1) * self.page_size, points[int(order[at[last]])]

    def claim(
        self, request_id: str, ids: Sequence[int], prompt_tokens: int | None = None
    ) -> int:
        """The prompt's cached prefix at arrival, which falls while the request waits
        if the engine evicts what it ends at (lost())."""
        hashes = prefix_hashes(ids)
        length = len(ids) if prompt_tokens is None else prompt_tokens
        cached, end = self.estimate(hashes, length)
        if end is not None:
            self.claims[request_id] = Claim(hashes, length, cached, end)
            self.resting.setdefault(end, set()).add(request_id)
        return cached

    def unclaim(self, request_id: str) -> Claim | None:
        """The request no longer waits: forget its claim, and any shrink of it not
        yet reported."""
        claim = self.claims.pop(request_id, None)
        if claim is not None:
            resting = self.resting.get(claim.page)
            if resting is not None:
                resting.discard(request_id)
                if not resting:
                    del self.resting[claim.page]
        self.shrunk.pop(request_id, None)
        return claim

    def lost(self) -> list[tuple[str, int]]:
        """The waiting requests whose claims shrank, with what they count on now."""
        shrunk, self.shrunk = list(self.shrunk.items()), {}
        return shrunk
