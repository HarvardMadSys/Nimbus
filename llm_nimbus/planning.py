"""The planning the SLO-aware policies share: pace targets, the admission check,
and certificates, over the Router's snapshot."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from llm_nimbus.profile import BlockSkeleton, Profile
from llm_nimbus.router import RequestState, Snapshot

EPSILON_MS = 1e-6
# How near the earliest pace target a block row's must lie for prefill_block to
# check it: far beyond the rounding of millisecond clocks, so that no row past it
# can hold the earliest target.
TIE_MS = 1.0
DECODE = "decode"

# A planned resident: (request id, tokens generated, first-token time).
PlannedResident = tuple[str, int, float]


class Block(NamedTuple):
    """A batch's prefill as the engine runs it: when the last prompt finishes, at
    the latest, the residents then, members included, whether it is on time
    (Planner.prefill_block), and the decode passes it gives each resident."""

    end_ms: float
    residents: list[PlannedResident]
    on_time: bool
    decodes: int


class Prefill(NamedTuple):
    """A plan step that prefills a batch, and the decode passes the plan counts
    on it giving each resident."""

    members: tuple[str, ...]
    decodes: int


def requests(snapshot: Snapshot) -> dict[str, RequestState]:
    """The snapshot's residents, in-flight requests, and waiting requests, by id."""
    return {
        r.request_id: r
        for r in (*snapshot.residents, *snapshot.in_flight, *snapshot.waiting)
    }


class Planner:
    """Pure planning over a profile, keeping the block skeletons it builds
    (prefill_block)."""

    # The block skeletons kept, the oldest dropped first: a plan reuses one for
    # every decode step it runs before a batch.
    SKELETONS = 256

    def __init__(self, profile: Profile) -> None:
        self.profile = profile
        self.step = profile.step
        self.tpot_ms = profile.slo.tpot_ms
        self.skeletons: dict[tuple, BlockSkeleton] = {}

    # Physics ----------------------------------------------------------------

    def batch_duration_ms(self, batch: Sequence[RequestState]) -> float:
        """A prefill batch's planned duration, margin included, zero if empty."""
        return self.profile.prefill_ms(
            [(info.prompt_tokens, info.cached_tokens) for info in batch]
        )

    def decode_duration_ms(self, residents: int, kv_tokens: int) -> float:
        return self.profile.decode_ms(residents, kv_tokens)

    @staticmethod
    def resident_kv(
        table: Mapping[str, RequestState], prefixes: Mapping[str, int]
    ) -> int:
        """KV tokens residents hold: the prompt less its last token, plus the output."""
        return sum(table[i].prompt_tokens - 1 + k for i, k in prefixes.items())

    def pace_target_ms(
        self, info: RequestState, generated: int, first_ms: float
    ) -> float:
        """The latest end of the decode producing token generated + 1: the first
        token plus TPOT per token after it. The response may end at any token, so
        its mean from the first token stays within TPOT only if every token keeps
        that pace."""
        return first_ms + generated * self.tpot_ms

    # Checks -----------------------------------------------------------------

    def drain_on_pace(
        self,
        table: Mapping[str, RequestState],
        start_ms: float,
        residents: Sequence[PlannedResident],
    ) -> bool:
        """Whether back-to-back decodes from start_ms keep every resident on its
        targets through its output allowance, assuming no admissions and no
        completions. Decodes never shorten, so each resident's lateness is convex
        and checking the first and last decodes before its allowance suffices."""
        if not residents:
            return True
        count = len(residents)
        kv = sum(table[i].prompt_tokens - 1 + k for i, k, _ in residents)
        kv_limit = sum(
            table[i].prompt_tokens - 1 + max(table[i].allowance - 1, k)
            for i, k, _ in residents
        )
        first_ms = self.decode_duration_ms(count, kv)
        last_ms = self.decode_duration_ms(count, kv_limit)
        if last_ms <= self.tpot_ms:
            # No decode before the allowances takes longer than a TPOT, so a
            # resident whose next token is on pace stays on it, and the earliest
            # next target decides for all.
            return (
                start_ms + first_ms
                <= min(self.pace_target_ms(table[i], k, f) for i, k, f in residents)
                + EPSILON_MS
            )
        growth_ms = self.step.decode_kv_attention_work_ms * count
        ramp = math.ceil((kv_limit - kv) / count)

        def elapsed_ms(decodes: int) -> float:
            ramped = min(decodes, ramp)
            return (
                ramped * first_ms
                + growth_ms * ramped * (ramped - 1) / 2
                + (decodes - ramped) * last_ms
            )

        for request_id, generated, first_token_ms in residents:
            info = table[request_id]
            remaining = max(1, info.allowance - generated)
            for decode in (0, remaining - 1):
                if (
                    start_ms + elapsed_ms(decode + 1)
                    > self.pace_target_ms(info, generated + decode, first_token_ms)
                    + EPSILON_MS
                ):
                    return False
        return True

    def decode_is_feasible(
        self,
        table: Mapping[str, RequestState],
        prefixes: Mapping[str, int],
        start_ms: float,
        first_tokens_ms: Mapping[str, float],
    ) -> bool:
        """Whether the next decode step meets every target within context and KV."""
        if not prefixes:
            return True
        # TODO: residents miss pace targets more often than this check predicts.
        # One cause is a batch member whose own prefill ends before its batch's:
        # it is paced from the first token it then gets and waits out the rest.
        # A long first decode after a prefill, which the step model lacks, may
        # explain part; at page size one, so may the event loop's time on SGLang's
        # cache events, one per stored token (Sglang.apply).
        context = self.profile.context_tokens
        if any(table[i].prompt_tokens + k + 1 > context for i, k in prefixes.items()):
            return False
        if (
            sum(table[i].prompt_tokens + k for i, k in prefixes.items())
            > self.profile.kv_capacity_tokens
        ):
            return False
        end_ms = start_ms + self.decode_duration_ms(
            len(prefixes), self.resident_kv(table, prefixes)
        )
        return all(
            end_ms <= self.pace_target_ms(table[i], k, first_tokens_ms[i]) + EPSILON_MS
            for i, k in prefixes.items()
        )

    def prefill_block(
        self,
        table: Mapping[str, RequestState],
        start_ms: float,
        residents: Sequence[PlannedResident],
        batch: Sequence[str],
        *,
        planned: bool = False,
    ) -> Block:
        """A batch sent at start_ms, as the engine's passes run it (Profile.block):
        every member's first token must meet its TTFT deadline and, on a mixed
        engine, every token a pass gives a resident its pace target. A member is
        paced from its first token, so on a mixed engine each must also get its
        own with the block's last pass, whichever residents end: one that came
        earlier would sit through the later passes with no slack banked. Every
        member is assumed to need decoding, and no resident to end. A planned
        block allows for residents that end before it starts."""
        prompts = tuple((table[i].prompt_tokens, table[i].cached_tokens) for i in batch)
        # Whether the members' first tokens can come apart (BlockSkeleton).
        apart = False
        if not self.profile.mixes or not batch:
            passes = self.profile.block(
                [(table[i].prompt_tokens, k) for i, k, _ in residents],
                prompts,
                planned=planned,
            )
        else:
            # As Profile.block, from a skeleton kept for the decode steps a plan
            # runs before the batch, which change only the residents' KV.
            key = (len(residents), prompts, planned)
            skeleton = self.skeletons.get(key)
            if skeleton is None:
                if len(self.skeletons) >= self.SKELETONS:
                    del self.skeletons[next(iter(self.skeletons))]
                skeleton = self.profile.block_skeleton(
                    len(residents), prompts, planned=planned
                )
                self.skeletons[key] = skeleton
            passes = self.profile.block_passes(
                skeleton,
                sum(table[i].prompt_tokens - 1 + k for i, k, _ in residents),
            )
            apart = skeleton.apart
        if not self.profile.mixes:
            current = list(residents)
            on_time = True
            end_ms = start_ms
            for step in passes:
                end_ms = start_ms + step.end_ms
                for j in step.finished:
                    on_time &= end_ms <= table[batch[j]].ttft_deadline_ms + EPSILON_MS
                    current.append((batch[j], 1, end_ms))
            return Block(end_ms, current, on_time, 0)
        # Each pass decodes every row once, moving every row's target by the same
        # TPOT, so the rows keep the order of their targets, and a pass is on time
        # for every row if it is for those whose targets lie within TIE_MS of the
        # earliest: the rest lie too far behind for rounding to bring them level.
        # Only those are checked, each target computed as pace_target_ms computes
        # it, so the check decides as checking every row would, in time that does
        # not grow with the rows. A row is (request, tokens at the pass it joined,
        # first token, the pass it joined); its key, its target less the passes
        # since, orders the rows.
        keys = [self.pace_target_ms(table[i], k, f) for i, k, f in residents]
        earliest = min(keys, default=math.inf)
        tied = [
            (i, k, f, 0)
            for (i, k, f), key in zip(residents, keys)
            if key <= earliest + TIE_MS
        ]
        members: list[tuple[str, int, float]] = []
        on_time = not apart
        end_ms = start_ms
        for index, step in enumerate(passes):
            end_ms = start_ms + step.end_ms
            if on_time:
                on_time = all(
                    end_ms
                    <= self.pace_target_ms(table[i], k + index - at, f) + EPSILON_MS
                    for i, k, f, at in tied
                )
            for j in step.finished:
                on_time &= end_ms <= table[batch[j]].ttft_deadline_ms + EPSILON_MS
                members.append((batch[j], index, end_ms))
                # It decodes from the next pass, its first token at this one's end.
                row = (batch[j], 1, end_ms, index + 1)
                key = self.row_key(table, row)
                if key < earliest:
                    earliest = key
                    tied = [
                        r for r in tied if self.row_key(table, r) <= earliest + TIE_MS
                    ]
                if key <= earliest + TIE_MS:
                    tied.append(row)
        count = len(passes)
        current = [(i, k + count, f) for i, k, f in residents]
        current += [(i, count - index, f) for i, index, f in members]
        return Block(end_ms, current, on_time, count)

    def row_key(
        self, table: Mapping[str, RequestState], row: tuple[str, int, float, int]
    ) -> float:
        """A block row's pace target at the pass it joined, less the passes before:
        a pass moves every row's target alike, so keys order the rows' targets."""
        i, k, f, at = row
        return self.pace_target_ms(table[i], k, f) - at * self.tpot_ms

    def admissible(
        self,
        table: Mapping[str, RequestState],
        batch: Sequence[str],
        admit_ms: float,
        residents: Mapping[str, int],
        first_tokens_ms: Mapping[str, float],
        *,
        planned: bool = False,
    ) -> bool:
        """What the local route serves, context and KV reservations, the batch's
        prefill (prefill_block), and the decode step after it, for the residents
        and the batch's members alike; planned for a batch that starts behind
        steps the engine runs first, in which residents may end."""
        context = self.profile.context_tokens
        if any(table[i].prompt_tokens + table[i].allowance > context for i in batch):
            return False
        block = self.prefill_block(
            table,
            admit_ms,
            [(i, k, first_tokens_ms[i]) for i, k in residents.items()],
            batch,
            planned=planned,
        )
        if not block.on_time:
            return False
        prefixes = {i: k for i, k, _ in block.residents}
        cap = self.profile.max_running_requests
        if cap is not None and len(prefixes) > cap:
            return False
        reserved = sum(
            table[i].prompt_tokens + max(table[i].allowance, k)
            for i, k in prefixes.items()
        )
        if reserved > self.profile.kv_capacity_tokens:
            return False
        firsts = {i: f for i, _, f in block.residents}
        return self.decode_is_feasible(table, prefixes, block.end_ms, firsts)

    # Certificates -------------------------------------------------------------

    def batch_size(
        self,
        table: Mapping[str, RequestState],
        start_ms: float,
        residents: Sequence[PlannedResident],
        reserved: int,
        queue: Sequence[tuple[float, str]],
    ) -> int:
        """The longest queue prefix one batch planned at start_ms admits: its
        prefill keeps every deadline (prefill_block), reservations fit, and pacing
        holds through the allowance for residents and members alike."""
        added = 0
        cap = self.profile.max_running_requests
        # The longest prefix the running cap and the KV reservations allow.
        limit = 0
        for size, (_, request_id) in enumerate(queue, 1):
            if cap is not None and len(residents) + size > cap:
                break
            info = table[request_id]
            added += info.prompt_tokens + info.allowance
            if reserved + added > self.profile.kv_capacity_tokens:
                break
            limit = size

        def paced(size: int) -> bool:
            block = self.prefill_block(
                table, start_ms, residents, [i for _, i in queue[:size]], planned=True
            )
            return block.on_time and self.drain_on_pace(
                table, block.end_ms, block.residents
            )

        if self.profile.mixes:
            for size in range(1, limit + 1):
                if not paced(size):
                    return size - 1
            return limit
        # Prefilling first, a longer batch ends later, for its members and the
        # residents alike, and leaves more rows to decode, so a prefix that fails
        # rules out every longer one: double the prefix until one fails, then
        # bisect, rather than try each in turn.
        fits, fails = 0, 1
        while fails <= limit and paced(fails):
            fits, fails = fails, 2 * fails
        fails = min(fails, limit + 1)
        while fails - fits > 1:
            middle = (fits + fails) // 2
            if paced(middle):
                fits = middle
            else:
                fails = middle
        return fits

    def certify(
        self,
        table: Mapping[str, RequestState],
        start_ms: float,
        residents: Sequence[PlannedResident],
        committed: Iterable[str],
    ) -> list | None:
        """A plan prefilling every committed request by its deadline from the state
        at start_ms, the next moment the router can send a batch, or None. Batches
        are queue prefixes that pass the admission checks. While residents run,
        the engine decodes the steps it has ahead of the router (Profile.steps_ahead)
        before it takes a batch sent at the plan's start or once a batch's first
        tokens come, so a batch follows that many decodes at least; the plan also
        decodes whenever the next request cannot start yet, and before a partial
        batch when one decode lets the batch take more. No resident completes, so
        the plan is a certificate."""
        queue = [
            (table[i].ttft_deadline_ms, i)
            for i in sorted(committed, key=lambda i: (table[i].arrival_ms, i))
        ]
        residents = list(residents)

        def kv_now() -> tuple[int, int]:
            """The residents' KV and their KV reservations."""
            return (
                sum(table[i].prompt_tokens - 1 + k for i, k, _ in residents),
                sum(
                    table[i].prompt_tokens + max(table[i].allowance, k)
                    for i, k, _ in residents
                ),
            )

        kv, reserved = kv_now()
        time_ms = start_ms
        steps: list = []
        # Decodes since the plan's start or its last batch.
        decoded = 0
        while queue:
            head_deadline_ms, head = queue[0]
            fits = (
                reserved + table[head].prompt_tokens + table[head].allowance
                <= self.profile.kv_capacity_tokens
            )
            if not fits:
                return None
            ready = decoded >= self.profile.steps_ahead or not residents
            size = (
                self.batch_size(table, time_ms, residents, reserved, queue)
                if fits and ready
                else 0
            )
            decode_ms = self.decode_duration_ms(len(residents), kv)
            on_pace = all(
                time_ms + decode_ms <= self.pace_target_ms(table[i], k, f) + EPSILON_MS
                for i, k, f in residents
            )
            growth = sum(k >= table[i].allowance for i, k, _ in residents)
            if (
                residents
                and on_pace
                and 0 < size < len(queue)
                and self.batch_size(
                    table,
                    time_ms + decode_ms,
                    [(i, k + 1, f) for i, k, f in residents],
                    reserved + growth,
                    queue,
                )
                > size
            ):
                size = 0
            if size:
                batch = tuple(i for _, i in queue[:size])
                block = self.prefill_block(
                    table, time_ms, residents, batch, planned=True
                )
                time_ms, residents = block.end_ms, block.residents
                kv, reserved = kv_now()
                steps.append(Prefill(batch, block.decodes))
                queue = queue[size:]
                decoded = 0
                continue
            if not residents or not on_pace:
                return None
            time_ms += decode_ms
            residents = [(i, k + 1, f) for i, k, f in residents]
            kv, reserved = kv_now()
            steps.append(DECODE)
            decoded += 1
            head_ms = self.batch_duration_ms([table[head]])
            if time_ms + head_ms > head_deadline_ms + EPSILON_MS:
                return None
        return steps

    # State for planning ---------------------------------------------------------

    @staticmethod
    def decoding(snapshot: Snapshot) -> bool:
        """Whether a decode step is in flight: residents decode and no prefill
        runs. Planning starts after it."""
        return (
            not snapshot.in_flight
            and snapshot.decode_started_ms is not None
            and bool(snapshot.residents)
        )

    def ahead(self, snapshot: Snapshot) -> int:
        """The decode steps the engine runs before a batch sent now, as it decodes
        the residents: those it has ahead of the router (Profile.steps_ahead),
        and none while it holds none."""
        if snapshot.in_flight or not snapshot.residents:
            return 0
        return self.profile.steps_ahead

    def dispatch_state(self, snapshot: Snapshot) -> tuple[float, list[PlannedResident]]:
        """When a batch sent at this boundary starts and its residents then: the
        GPU's planning state, after the decode steps the engine runs ahead of the
        router (ahead), every resident a token further for each."""
        start_ms, residents = self.planning_state(snapshot)
        steps = self.ahead(snapshot)
        if not steps:
            return start_ms, residents
        # With nothing in flight, the planned residents are the snapshot's, in order.
        start_ms += self.profile.decode_steps_ms(
            (
                (state.prompt_tokens, k)
                for state, (_, k, _) in zip(snapshot.residents, residents, strict=True)
            ),
            steps,
        )
        return start_ms, [(i, k + steps, f) for i, k, f in residents]

    def planning_state(self, snapshot: Snapshot) -> tuple[float, list[PlannedResident]]:
        """When the GPU frees and its residents then, from the action in flight as
        known when it started: a prefill batch ends at gpu_free_ms with its members
        as new residents and, on a mixed engine, each resident it found the tokens
        its passes give (block_end_counts); a decode step ends one step after it
        started with every resident one token further. That is the next moment the
        router can send a batch: certify plans from it, and a batch sent then waits
        behind the decode steps the engine has ahead (dispatch_state)."""
        residents: list[PlannedResident] = [
            (r.request_id, r.generated, r.first_token_ms) for r in snapshot.residents
        ]
        if snapshot.in_flight:
            start_ms = snapshot.gpu_free_ms
            residents = [
                (i, snapshot.block_end_counts.get(i, k), f) for i, k, f in residents
            ]
            residents += [(r.request_id, 1, start_ms) for r in snapshot.in_flight]
            return start_ms, residents
        if self.decoding(snapshot):
            kv = sum(r.prompt_tokens - 1 + r.generated for r in snapshot.residents)
            step_ms = self.decode_duration_ms(len(residents), kv)
            start_ms = max(snapshot.decode_started_ms + step_ms, snapshot.now_ms)
            return start_ms, [(i, k + 1, f) for i, k, f in residents]
        return snapshot.now_ms, residents
