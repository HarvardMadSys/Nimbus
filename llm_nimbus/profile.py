"""The profile: the step model's formulas and coefficients, the SLO contract, the
provider's latency line and prices, and the file the router serves with."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Any, NamedTuple

# Admission reserves at most this many output tokens per request, as SGLang does.
OUTPUT_TOKEN_ALLOWANCE = 4_096


@dataclass(frozen=True, slots=True)
class StepModel:
    """How long the engine's steps take, with coefficients measured on the engine as
    the router serves it, chunking and overlap on.

    A prefill batch costs its overhead plus, per prompt, work per computed token and
    causal attention work, the squared prompt length less the squared cached prefix.
    A decode step costs its overhead plus work per resident and per attended KV token.
    Prompts above the chunk size add the chunk overhead per extra chunk, every
    prompt in a batch adds a fixed cost of its own, for its bookkeeping and, on a
    hybrid model, copying its recurrent state, and every reused prefix token its
    reload, all zero unless the profile sets them.

    On an engine that mixes, decoding the residents in a pass that also prefills
    adds an overhead plus work per resident and per attended KV token to the pass's
    prompt pieces. A step model calibrated without mixing has none of these
    coefficients, and a mixed pass then adds a whole decode step. Each prompt token
    in a mixed pass may also attend over the KV of the residents decoding beside
    it, as llama.cpp's unified cache makes it, at a cost per pair, zero unless set.

    A decode step's line in the resident count is the default. llama.cpp's steps
    do not follow one: its CUDA backend multiplies up to 8 rows with one kernel
    and more with another (MMVQ_MAX_BATCH_SIZE), and the batched one's cost per
    row falls as rows are added, so on a DGX Spark a step grows by about 5 ms a
    resident up to 8, drops at 9, and grows ever more slowly after. Where
    calibration measured the step by resident count, decode_rows_ms holds what it
    found, each count with the step's cost there before any KV, and a step is
    read off those points, on a straight line between two of them and along the
    nearest pair's past either end, in place of the overhead and the work per
    resident; the cost per attended KV token is the same either way.
    """

    prefill_batch_overhead_ms: float
    prefill_token_work_ms: float
    prefill_attention_work_ms: float
    decode_step_overhead_ms: float
    decode_token_work_ms: float
    decode_kv_attention_work_ms: float
    prefill_chunk_overhead_ms: float = 0.0
    prefill_request_ms: float = 0.0
    prefill_cached_token_ms: float = 0.0
    mixed_decode_overhead_ms: float | None = None
    mixed_decode_token_work_ms: float | None = None
    mixed_decode_kv_attention_work_ms: float | None = None
    mixed_attention_work_ms: float = 0.0
    # llama.cpp only: (residents, ms) points of a decode step before KV, by count.
    decode_rows_ms: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        # A profile file gives the points as lists.
        points = tuple(
            sorted((int(rows), float(ms)) for rows, ms in self.decode_rows_ms)
        )
        object.__setattr__(self, "decode_rows_ms", points)

    @staticmethod
    def computed_tokens(prompt_tokens: int, cached_tokens: int) -> int:
        """Tokens a prefill computes: a full cache hit still recomputes the last one."""
        return max(1, prompt_tokens - cached_tokens)

    def prefill_work_ms(self, prompt_tokens: int, cached_tokens: int) -> float:
        """One prompt's prefill work in milliseconds, excluding the batch overhead."""
        computed = self.computed_tokens(prompt_tokens, cached_tokens)
        cached = prompt_tokens - computed
        return (
            self.prefill_token_work_ms * computed
            + self.prefill_attention_work_ms * (prompt_tokens**2 - cached**2)
            + self.prefill_cached_token_ms * cached
        )

    def prefill_batch_ms(
        self, prompts: Iterable[tuple[int, int]], chunk_size: int | None = None
    ) -> float:
        """A prefill batch's duration for (prompt, cached) token pairs; zero if empty."""
        prompts = list(prompts)
        if not prompts:
            return 0.0
        total = (
            self.prefill_batch_overhead_ms
            + self.prefill_request_ms * len(prompts)
            + sum(self.prefill_work_ms(prompt, cached) for prompt, cached in prompts)
        )
        if chunk_size:
            computed = sum(self.computed_tokens(p, c) for p, c in prompts)
            chunks = -(-computed // chunk_size)
            total += self.prefill_chunk_overhead_ms * max(0, chunks - 1)
        return total

    def pieces_ms(self, pieces: Iterable[tuple[int, int, int, int]]) -> float:
        """A mixed pass's prompt work, for pieces given as (prompt tokens, cached
        tokens, work tokens done before, work tokens now): each piece's tokens and
        causal attention, a prompt's first piece its per-prompt cost and cached
        reload, the batch overhead if a piece finishes its prompt, and the chunk
        overhead if a piece does not. A prompt's pieces together cost what
        prefill_batch_ms charges it alone; zero if empty."""
        total = 0.0
        finishing = partial = False
        for prompt, cached, done, count in pieces:
            work = self.computed_tokens(prompt, cached)
            begin = prompt - work + done
            total += self.prefill_token_work_ms * count + (
                self.prefill_attention_work_ms * ((begin + count) ** 2 - begin**2)
            )
            if done == 0:
                total += self.prefill_request_ms
                total += self.prefill_cached_token_ms * (prompt - work)
            if done + count == work:
                finishing = True
            else:
                partial = True
        if finishing:
            total += self.prefill_batch_overhead_ms
        if partial:
            total += self.prefill_chunk_overhead_ms
        return total

    def decode_rows_fixed_ms(self, residents: float) -> float:
        """A decode step's cost before KV for the resident count: the overhead plus
        the work per resident, or, where calibration measured the step by count
        (decode_rows_ms), its points' line at that count."""
        points = self.decode_rows_ms
        if not points:
            return self.decode_step_overhead_ms + self.decode_token_work_ms * residents
        if len(points) == 1:
            return points[0][1]
        # The pair of points the count lies between, or the nearest pair.
        upper = next(
            (k for k, (rows, _) in enumerate(points) if rows >= residents),
            len(points) - 1,
        )
        (low, low_ms), (high, high_ms) = (
            points[max(upper, 1) - 1],
            points[max(upper, 1)],
        )
        return max(0.0, low_ms + (high_ms - low_ms) * (residents - low) / (high - low))

    def decode_step_ms(self, residents: int, kv_tokens: int) -> float:
        """One decode step's duration for the resident count and attended KV tokens."""
        return (
            self.decode_rows_fixed_ms(residents)
            + self.decode_kv_attention_work_ms * kv_tokens
        )

    def decode_bound_ms(self, residents: int, kv_tokens: int) -> float:
        """The longest decode step of at most that many residents, each count at
        those KV tokens: the step itself on a line, which every resident adds to.
        Measured by count, a step can shorten as a resident joins, as llama.cpp's
        does from 8 to 9, so a plan checked with every resident decoding takes the
        longest step any of them leaves by ending."""
        fixed = self.decode_rows_fixed_ms(residents)
        for rows, ms in self.decode_rows_ms:
            if rows < residents:
                fixed = max(fixed, ms)
        return fixed + self.decode_kv_attention_work_ms * kv_tokens

    def decode_gap_ms(self, rows: int, kv_tokens: int) -> float:
        """At most what a decode step of up to rows residents holding kv_tokens costs
        beyond the same rows' decoding in a mixed pass, never less than zero:
        calibration can price mixed rows below a decode step's, and nothing more
        when uncalibrated."""
        mixed_ms, row_ms, kv_ms = self.mixed_decode_terms()
        gap_kv_ms = max(0.0, self.decode_kv_attention_work_ms - kv_ms)
        if not self.decode_rows_ms:
            fixed = (
                self.decode_step_overhead_ms
                - mixed_ms
                + max(0.0, self.decode_token_work_ms - row_ms) * rows
            )
        else:
            # Lines between points less a line: the most is at a point or at rows.
            counts = [rows, *(n for n, _ in self.decode_rows_ms if n < rows)]
            fixed = max(
                self.decode_rows_fixed_ms(n) - mixed_ms - row_ms * n for n in counts
            )
        return max(0.0, fixed + gap_kv_ms * kv_tokens)

    @property
    def mixed_calibrated(self) -> bool:
        """Whether the mixed decode cost was measured on an engine that mixes."""
        return self.mixed_decode_overhead_ms is not None

    def mixed_decode_terms(self) -> tuple[float, float, float]:
        """What decoding residents adds to a pass that also prefills: overhead, work
        per resident, and work per attended KV token; a decode step's when the
        mixed decode cost is uncalibrated."""
        if not self.mixed_calibrated:
            return (
                self.decode_step_overhead_ms,
                self.decode_token_work_ms,
                self.decode_kv_attention_work_ms,
            )
        return (
            self.mixed_decode_overhead_ms,
            self.mixed_decode_token_work_ms,
            self.mixed_decode_kv_attention_work_ms,
        )

    def mixed_decode_ms(self, residents: int, kv_tokens: int) -> float:
        """What decoding the residents adds to a pass's prompt pieces."""
        overhead, row, kv = self.mixed_decode_terms()
        return overhead + row * residents + kv * kv_tokens

    def mixed_attention_ms(self, prompt_tokens: int, kv_tokens: int) -> float:
        """What a mixed pass adds for its prompt tokens attending over the KV tokens
        of the residents decoding beside them."""
        return self.mixed_attention_work_ms * prompt_tokens * kv_tokens

    # Terms: what each coefficient multiplies in the durations above, which are
    # linear in the coefficients, so calibration can fit them.

    @classmethod
    def prefill_batch_terms(
        cls, prompts: Iterable[tuple[int, int]], chunk_size: int | None = None
    ) -> Counter:
        """The terms of prefill_batch_ms."""
        terms: Counter = Counter()
        prompts = list(prompts)
        if not prompts:
            return terms
        computed = [cls.computed_tokens(prompt, cached) for prompt, cached in prompts]
        terms["prefill_batch_overhead_ms"] = 1
        terms["prefill_request_ms"] = len(prompts)
        for (prompt, _), work in zip(prompts, computed):
            terms["prefill_token_work_ms"] += work
            terms["prefill_attention_work_ms"] += prompt**2 - (prompt - work) ** 2
            terms["prefill_cached_token_ms"] += prompt - work
        if chunk_size:
            chunks = -(-sum(computed) // chunk_size)
            terms["prefill_chunk_overhead_ms"] = max(0, chunks - 1)
        return terms

    @classmethod
    def pieces_terms(cls, pieces: Iterable[tuple[int, int, int, int]]) -> Counter:
        """The terms of pieces_ms."""
        terms: Counter = Counter()
        finishing = partial = False
        for prompt, cached, done, count in pieces:
            work = cls.computed_tokens(prompt, cached)
            begin = prompt - work + done
            terms["prefill_token_work_ms"] += count
            terms["prefill_attention_work_ms"] += (begin + count) ** 2 - begin**2
            if done == 0:
                terms["prefill_request_ms"] += 1
                terms["prefill_cached_token_ms"] += prompt - work
            if done + count == work:
                finishing = True
            else:
                partial = True
        if finishing:
            terms["prefill_batch_overhead_ms"] += 1
        if partial:
            terms["prefill_chunk_overhead_ms"] += 1
        return terms

    @staticmethod
    def decode_terms(residents: int, kv_tokens: int) -> Counter:
        """The terms of decode_step_ms."""
        return Counter(
            decode_step_overhead_ms=1,
            decode_token_work_ms=residents,
            decode_kv_attention_work_ms=kv_tokens,
        )

    def mixed_decode_counts(self, residents: int, kv_tokens: int) -> Counter:
        """The terms of mixed_decode_ms: the mixed decode coefficients', or a decode
        step's when those are uncalibrated."""
        if not self.mixed_calibrated:
            return self.decode_terms(residents, kv_tokens)
        return Counter(
            mixed_decode_overhead_ms=1,
            mixed_decode_token_work_ms=residents,
            mixed_decode_kv_attention_work_ms=kv_tokens,
        )

    @staticmethod
    def mixed_attention_terms(prompt_tokens: int, kv_tokens: int) -> Counter:
        """The terms of mixed_attention_ms."""
        return Counter(mixed_attention_work_ms=prompt_tokens * kv_tokens)

    def duration_ms(self, terms: Counter) -> float:
        """The duration terms add up to under these coefficients."""
        return sum(getattr(self, name) * value for name, value in terms.items())


@dataclass(frozen=True, slots=True)
class SLO:
    """The deployment's contract: the TTFT budget line, the mean TPOT, and the
    output allowance admission reserves. The operator's, never measured: the budget
    is set with the provider, whose line must stay within it."""

    ttft_fixed_ms: float
    ttft_per_token_ms: float
    ttft_threshold_tokens: int
    tpot_ms: float
    output_allowance_tokens: int = OUTPUT_TOKEN_ALLOWANCE

    def ttft_budget_ms(self, prompt_tokens: int) -> float:
        """The first token's budget after arrival, from the full prompt length."""
        return self.ttft_fixed_ms + self.ttft_per_token_ms * max(
            0, prompt_tokens - self.ttft_threshold_tokens
        )

    def token_due_ms(self, first_token_ms: float, token: int) -> float:
        """When token k, counted from one, is due for the response's mean to stay
        within TPOT if it ends there: the first token plus k - 1 TPOTs."""
        return first_token_ms + (token - 1) * self.tpot_ms

    def output_allowance(
        self, prompt_tokens: int, context_tokens: int, max_new_tokens: int | None = None
    ) -> int:
        """Output tokens admission reserves: the allowance capped by what the context
        leaves and by the client's limit, and at least one."""
        left = context_tokens - prompt_tokens
        if max_new_tokens is not None:
            left = min(left, max_new_tokens)
        return max(1, min(self.output_allowance_tokens, left))


@dataclass(frozen=True, slots=True)
class Provider:
    """The remote provider: its first-token latency, fixed plus per input token, its
    interval between later tokens, and its prices per token, with the discount on
    cached input; and its margin, the time the router's dispatch and the network add
    before its first token, which the cutoff leaves."""

    ttft_fixed_ms: float
    ttft_per_input_token_ms: float
    stream_ms_per_token: float
    input_usd_per_token: float
    output_usd_per_token: float
    cached_input_discount: float = 0.0
    # Replaying a busy hour against the mock provider, a request sent at its cutoff
    # had its first token up to 28 ms past the line, the router's send, the mock,
    # and the relay together, leaving out sends that waited on connections the
    # upstreams now keep ready.
    margin_ms: float = 30.0

    def ttft_ms(self, prompt_tokens: int) -> float:
        """The first token's latency with nothing cached, since the router cannot
        see the provider's cache."""
        return self.ttft_fixed_ms + self.ttft_per_input_token_ms * prompt_tokens

    def meets_tpot(self, slo: SLO) -> bool:
        """Whether the provider's stream keeps the TPOT SLO, so remote service can
        meet the SLOs at all."""
        return self.stream_ms_per_token <= slo.tpot_ms

    def cost_usd(
        self, prompt_tokens: int, cached_tokens: int, output_tokens: int
    ) -> float:
        cached_usd_per_token = (
            1 - self.cached_input_discount
        ) * self.input_usd_per_token
        return (
            self.input_usd_per_token * (prompt_tokens - cached_tokens)
            + cached_usd_per_token * cached_tokens
            + self.output_usd_per_token * output_tokens
        )


@dataclass(frozen=True, slots=True)
class Pass:
    """One engine pass of a batch's prefill: when it ends at the latest, counted
    from the batch's dispatch, and the batch positions whose prompts it finishes."""

    end_ms: float
    finished: tuple[int, ...]


class PassPlan(NamedTuple):
    """One pass of a block as its skeleton holds it: what the residents' KV leaves
    alone, from the prompts it finishes and the rows decoding in it to the counts
    and costs its margin takes, and the KV the pass adds."""

    finished: tuple[int, ...]
    rows: int
    moved: int
    pieces_ms: float
    early_ms: float
    freed: int
    idle: int
    left: int
    starting_ms: float
    batch_overhead_ms: float
    chunk_overhead_ms: float
    replaceable: bool
    kv_added: int


class BlockSkeleton(NamedTuple):
    """A block's passes but for the residents' KV (Profile.block_skeleton), how
    it ends early, if it does: once a pass cannot fit any prompt work, or once
    several prompts on an engine that orders them by slot fill a pass; and whether
    its first tokens can come apart: a prompt's before the block's last pass,
    because a pass finishes it while prompt work is left or the rows residents
    free by ending can."""

    passes: list[PassPlan]
    token_ms: float
    rows_all: int
    batch_kv: int
    members: int
    ending: str | None = None
    apart: bool = False


@dataclass(frozen=True, slots=True)
class Profile:
    """Everything the router serves with, as one JSON file."""

    name: str
    workload: str
    step: StepModel
    slo: SLO
    provider: Provider
    kv_capacity_tokens: int
    # The engine's context, the longest prompt plus output it serves.
    context_tokens: int
    # The model's context, which bounds a request on either route: the provider
    # serves up to it, and the engine up to context_tokens, which may be less, as
    # llama.cpp's slots are. None when the engine serves the model's whole context.
    model_context_tokens: int | None = None
    # The engine's cap on concurrently running requests, None for no cap.
    max_running_requests: int | None = None
    chunk_size_tokens: int | None = None
    # Whether the engine mixes decodes into prefill passes, as SGLang does with
    # --enable-mixed-chunk: while a prompt it was sent has work left, each pass
    # decodes one token for every running request and fills the rest of the chunk
    # size with prompt pieces, in the order sent. Otherwise prefill comes first and
    # running requests pause for it.
    mixed_batches: bool = False
    # The fewest prompt tokens a mixed pass puts in a piece that leaves work for a
    # later pass; SGLang and llama.cpp take whatever room a pass has left, SGLang in
    # whole pages for a prompt it starts (page_size).
    min_chunk_tokens: int = 1
    # The engine's KV page: SGLang charges every piece a pass prefills its whole
    # pages, and starts a prompt that does not fit with whole pages.
    page_size: int = 1
    # Whether a mixed pass takes prompt pieces in the order of the engine's slots
    # rather than the order sent, as llama.cpp does. The router puts a request in
    # the slot that holds its cached prefix, so it cannot also order the slots: a
    # batch of several prompts must then never fill a pass, so that every pass
    # takes each prompt's next piece whatever their order.
    slot_order: bool = False
    # Where a mixed engine ends a prompt's pieces, as counts of its tokens left: its
    # last tokens run in passes of their own, as llama.cpp splits them to save the
    # context checkpoints sliding-window and recurrent models reuse prompts from.
    # A batch's bounds then hold on an engine that also orders prompts by slot, as
    # llama.cpp does, since split prompts' pieces interleave.
    tail_tokens: tuple[int, ...] = ()
    # The decode steps the engine has started or formed by the time a step's tokens
    # reach the router while requests run, which a batch sent then waits behind:
    # one for an engine that forms each step as it sends the last one's tokens, as
    # llama.cpp does, and two under SGLang's overlap scheduler, which forms each
    # step while the one before it runs.
    steps_ahead: int = 1
    # Added to every planned prefill batch and decode step, for the dispatch lag and
    # timing noise the step model leaves out.
    margins_ms: dict[str, float] = field(default_factory=dict)
    # Where the coefficients came from: engine release and flags, GPU, model, date.
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def mixes(self) -> bool:
        """Whether prefills run as mixed passes: the engine mixes, and chunks."""
        return self.mixed_batches and bool(self.chunk_size_tokens)

    @property
    def model_context(self) -> int:
        """The longest prompt plus output either route serves: the model's context,
        never less than the engine's."""
        return max(self.model_context_tokens or 0, self.context_tokens)

    def holds(self, prompt_tokens: int, max_new_tokens: int | None) -> bool:
        """Whether the engine's context holds a request with the room the provider
        would give it: its prompt plus its output limit, or without one, plus the
        output allowance the model's context leaves it. A request it does not hold
        goes to the provider. Always true within the model's context when the
        engine serves all of it."""
        if max_new_tokens is None:
            max_new_tokens = min(
                self.slo.output_allowance_tokens, self.model_context - prompt_tokens
            )
        return prompt_tokens + max(1, max_new_tokens) <= self.context_tokens

    def prefill_ms(self, prompts: Iterable[tuple[int, int]]) -> float:
        """A planned prefill batch: the step model's duration plus the prefill
        margin; zero if empty."""
        base = self.step.prefill_batch_ms(prompts, self.chunk_size_tokens)
        return base + self.margins_ms.get("prefill", 0.0) if base else 0.0

    def decode_ms(self, residents: int, kv_tokens: int) -> float:
        """A planned decode step: the step model's longest for at most those
        residents (StepModel.decode_bound_ms), so that a resident's ending never
        lengthens a planned step, plus the decode margin."""
        return self.step.decode_bound_ms(residents, kv_tokens) + self.margins_ms.get(
            "decode", 0.0
        )

    def decode_steps_ms(
        self, residents: Iterable[tuple[int, int]], steps: int
    ) -> float:
        """How long steps planned decode steps take back to back, for residents as
        (prompt tokens, tokens generated): each finds every resident a token
        further than the last."""
        rows = list(residents)
        kv = sum(prompt - 1 + generated for prompt, generated in rows)
        return sum(
            self.decode_ms(len(rows), kv + step * len(rows)) for step in range(steps)
        )

    def mixed_decode_ms(self, residents: int, kv_tokens: int) -> float:
        """What decoding the residents adds to a planned mixed pass: the step model's
        mixed decode cost plus the mixed margin, or, uncalibrated, a decode step
        plus the decode margin."""
        margin = "mixed" if self.step.mixed_calibrated else "decode"
        return self.step.mixed_decode_ms(residents, kv_tokens) + self.margins_ms.get(
            margin, 0.0
        )

    def next_piece(self, left: int) -> int:
        """The most of a prompt's remaining work one piece takes: all of it, or up
        to the next point the engine splits its last tokens off at."""
        return left - max((t for t in self.tail_tokens if t < left), default=0)

    def pass_pieces(
        self, queue: Sequence[tuple[int, int, int]], room: int
    ) -> list[int]:
        """How much of each queued prompt's remaining work, in the order sent, a
        mixed pass with room tokens for prompts takes, for prompts as (work tokens
        left, work tokens done, cached tokens): a prompt whose next piece fits
        takes it, finishing or stopping where the engine splits it (next_piece),
        and the first whose piece does not fit takes the room left if that is at
        least the minimum chunk, which ends the pass's pieces.

        Pages, as SGLang counts them: every piece takes its whole pages of the
        room, and a prompt not yet started fits only if its whole pages do, and
        otherwise starts with the whole pages that fit, ending on a page boundary.
        A prompt already started takes whatever room is left."""
        page = self.page_size
        counts = []
        for left, done, cached in queue:
            piece = self.next_piece(left)
            pages = -(-piece // page) * page
            if (piece if done else pages) <= room:
                counts.append(piece)
                room -= pages
                continue
            cut = room
            if not done:
                cut = (cached + room // page * page) // page * page - cached
            if cut >= self.min_chunk_tokens:
                counts.append(cut)
            break
        return counts

    def block(
        self,
        residents: Sequence[tuple[int, int]],
        batch: Sequence[tuple[int, int]],
        *,
        planned: bool = False,
    ) -> list[Pass]:
        """The passes the engine runs a batch's prefill in, from its dispatch, with
        residents as (prompt tokens, tokens generated) and the batch's prompts as
        (prompt tokens, cached tokens), in the order sent.

        Prefilling first, one pass of prefill_ms runs the batch while the residents
        pause. Mixing, each pass decodes every resident once, at mixed_decode_ms,
        and fills the rest of the chunk size with prompt pieces in order
        (pass_pieces); a prompt decodes from the pass after the one that finishes
        it. A piece
        costs its tokens' work and causal attention, and a prompt's first piece
        its per-prompt cost and cached reload; a pass pays the batch overhead if
        it finishes a prompt and the chunk overhead if it leaves one unfinished,
        so a prompt's pieces alone cost what prefill_ms charges it, and its prompt
        tokens attend over the residents' KV besides (mixed_attention_ms). The
        prefill margin, for the dispatch, comes once, before the first pass.

        The passes assume no resident ends. One that does hands its decode row to
        the prompts, which can make a later pass end later, so each pass ends at
        the latest at its planned end plus a margin that bounds such shifts, and
        no earlier than a pass before it. Freed rows can also let the prompts
        finish passes early, and the engine then runs a decode step in each later
        pass's place, which costs more than the pass's decode rows when the mixed
        decode cost is calibrated below a decode step's; a pass the prompts could
        do without, and every pass after it, also allows for that difference. A
        planned block, rather than one sent now, also allows for residents that
        end before it starts. A pass that cannot fit any prompt work ends never,
        and so does a block of several prompts on an engine that orders them by
        slot once a pass cannot take each prompt's next piece.

        A mixed block runs in two parts: block_skeleton, all the residents' KV
        leaves alone, and block_passes, which prices that KV.
        """
        if not batch:
            return []
        if not self.mixes:
            return [Pass(self.prefill_ms(batch), tuple(range(len(batch))))]
        return self.block_passes(
            self.block_skeleton(len(residents), batch, planned=planned),
            sum(prompt - 1 + generated for prompt, generated in residents),
        )

    def block_skeleton(
        self, rows: int, batch: Sequence[tuple[int, int]], *, planned: bool = False
    ) -> BlockSkeleton:
        """What block computes for a mixing engine that the residents' KV leaves
        alone, for rows residents and a nonempty batch: each pass's prompt pieces
        and their cost, the rows decoding in it, and the counts its margin takes.
        One skeleton serves every block with the same rows and batch, such as the
        one a plan checks at each decode step it runs before the batch."""
        step = self.step
        work = [step.computed_tokens(prompt, cached) for prompt, cached in batch]
        # The prefix each prompt's work follows, which a full hit leaves short of
        # the last token.
        cached = [prompt - w for (prompt, _), w in zip(batch, work)]
        # Where each prompt's work starts and ends in the batch's, in order.
        ends = list(accumulate(work))
        starts = [end - w for end, w in zip(ends, work)]
        total = ends[-1]
        # What a prompt's first piece costs beyond its tokens.
        fixed = [
            step.prefill_request_ms + step.prefill_cached_token_ms * c for c in cached
        ]
        deepest = max(prompt for prompt, _ in batch)
        # A prompt token costs at most this, at the batch's deepest position, plus
        # its attention over the residents' KV, and a decode row saves at least
        # row_ms when its resident ends.
        token_ms = step.prefill_token_work_ms + step.prefill_attention_work_ms * (
            2 * deepest - 1
        )
        _, row_ms, kv_ms = step.mixed_decode_terms()
        skeleton = BlockSkeleton(
            passes=[],
            token_ms=token_ms,
            rows_all=rows + len(batch),
            batch_kv=sum(prompt - 1 for prompt, _ in batch),
            members=len(batch),
        )
        # The rows decoding in a pass: the residents, and every member whose
        # prompt an earlier pass finished.
        rows_now = rows
        processed = [0] * len(batch)
        queue = list(range(len(batch)))
        # Through the passes so far: work tokens done, decode rows ended residents
        # could free (through the last pass and through this one), room left
        # unused, short of the minimum chunk or a whole page or at a split, and the
        # cost of early decodes.
        done = freed_last = freed = idle = 0
        finishing_passes = partial_passes = 0
        early_ms = 0.0
        apart = False
        passes = skeleton.passes
        while queue:
            room = self.chunk_size_tokens - rows_now
            remaining = [
                (work[j] - processed[j], processed[j], cached[j]) for j in queue
            ]
            counts = self.pass_pieces(remaining, room)
            # Whether the room cut the pass short of a prompt's next piece.
            filled = counts != [self.next_piece(left) for left, _, _ in remaining]
            if filled and self.slot_order and len(batch) > 1:
                # The slots' order, not the order sent, would decide what fills
                # the pass.
                return skeleton._replace(ending="slot order")
            pieces = [(j, processed[j], count) for j, count in zip(queue, counts)]
            if not pieces:
                return skeleton._replace(ending="no room")
            freed_last = freed
            if planned or passes:
                freed += rows_now
            # A member whose prompt ends within as far ahead as the passes so far
            # can put the prompts may already be decoding.
            lead = min(freed_last + idle, total - done) if freed_last else 0
            # Its first token then comes before the block's last pass, unless it is
            # the last member, whose prompt ends the block.
            apart |= any(done < end <= done + lead for end in ends[:-1])
            if lead:
                # Its row, and its KV beside the pass's prompt tokens.
                early_ms += sum(
                    row_ms
                    + (kv_ms + step.mixed_attention_work_ms * self.chunk_size_tokens)
                    * (prompt + len(passes) + 1)
                    for (prompt, _), end in zip(batch, ends)
                    if done < end <= done + lead
                )
            # Whether the prompts could have finished in the passes so far, so that
            # the engine can run a decode step in this pass's place.
            replaceable = bool(freed_last) and lead == total - done
            finished = tuple(j for j, at, count in pieces if at + count == work[j])
            moved = sum(count for _, _, count in pieces)
            pieces_ms = step.pieces_ms(
                (*batch[j], at, count) for j, at, count in pieces
            )
            if done + moved < total:
                # Room below the minimum chunk or a whole page, or where every
                # prompt stopped at a split, which rows freed earlier can move
                # the split into.
                idle += room - moved
            done += moved
            apart |= bool(finished) and done < total
            finishing_passes += bool(finished)
            partial_passes += len(pieces) > len(finished)
            left = total - done
            # A prompt that starts earlier brings its first piece's cost along.
            ahead = min(freed + idle, left)
            starting_ms = (
                sum(
                    cost
                    for start, cost in zip(starts, fixed)
                    if done <= start < done + ahead
                )
                if freed
                else 0.0
            )
            passes.append(
                PassPlan(
                    finished=finished,
                    rows=rows_now,
                    moved=moved,
                    pieces_ms=pieces_ms,
                    early_ms=early_ms,
                    freed=freed,
                    idle=idle,
                    left=left,
                    starting_ms=starting_ms,
                    batch_overhead_ms=step.prefill_batch_overhead_ms
                    * (min(len(passes) + 1, len(batch)) - finishing_passes),
                    # Once the plan has no work left, no pass holds a partial chunk.
                    chunk_overhead_ms=step.prefill_chunk_overhead_ms
                    * max(0, len(passes) + 1 - partial_passes - (left == 0)),
                    replaceable=replaceable,
                    # Every row decodes a token, and each finished prompt joins as
                    # a row with its first token, holding its prompt.
                    kv_added=rows_now + sum(batch[j][0] for j in finished),
                )
            )
            rows_now += len(finished)
            for j, at, count in pieces:
                processed[j] = at + count
            queue = [j for j in queue if j not in finished]
        return skeleton._replace(apart=apart)

    def block_passes(self, skeleton: BlockSkeleton, kv: int) -> list[Pass]:
        """block's passes from its skeleton and the KV tokens the residents hold."""
        if skeleton.ending == "slot order":
            return [Pass(math.inf, tuple(range(skeleton.members)))]
        step = self.step
        _, row_ms, _ = step.mixed_decode_terms()
        clock_ms = latest_ms = self.margins_ms.get("prefill", 0.0)
        # The KV residents and members alike hold before any pass, for a decode
        # step run in a pass's place.
        kv_base = kv + skeleton.batch_kv
        # What decode steps run in the place of passes the prompts could do without
        # cost beyond them, and the most KV residents held in a pass.
        extra_ms = 0.0
        peak_kv = 0
        passes: list[Pass] = []
        for index, plan in enumerate(skeleton.passes):
            peak_kv = max(peak_kv, kv)
            clock_ms += plan.pieces_ms + step.mixed_attention_ms(plan.moved, kv)
            if plan.rows:
                clock_ms += self.mixed_decode_ms(plan.rows, kv)
            # Until a row can have been freed, the passes run as planned.
            margin_ms = 0.0
            if plan.freed:
                # The costliest number of freed rows: as many as still move tokens
                # if a token costs more than a row, and otherwise the one row that
                # opens the idle room. A token moved into an earlier pass attends
                # over at most the most KV residents held in one.
                moved_ms = skeleton.token_ms + step.mixed_attention_work_ms * peak_kv
                rows = (
                    min(plan.freed, max(1, plan.left - plan.idle))
                    if moved_ms > row_ms
                    else 1
                )
                margin_ms = (
                    plan.early_ms
                    + max(
                        0.0,
                        min(rows + plan.idle, plan.left) * moved_ms - rows * row_ms,
                    )
                    + plan.starting_ms
                    + plan.batch_overhead_ms
                    + plan.chunk_overhead_ms
                )
            if plan.replaceable:
                # The step costs at most this more than the pass's decode rows,
                # with every resident and member decoding at the KV each can hold
                # by now.
                kv_all = kv_base + skeleton.rows_all * index
                extra_ms += step.decode_gap_ms(skeleton.rows_all, kv_all)
            latest_ms = max(latest_ms, clock_ms + margin_ms + extra_ms)
            passes.append(Pass(latest_ms, plan.finished))
            kv += plan.kv_added
        if skeleton.ending == "no room":
            passes.append(Pass(math.inf, ()))
        return passes

    def block_terms(
        self, batch: Sequence[tuple[int, int]], output_tokens: int | None = None
    ) -> Counter:
        """The step model's terms of the time a batch sent to an idle engine takes
        to its last first token: its passes as block runs them in the order sent,
        with no margins, the prompts that finish early decoding in the passes
        after at the mixed decode cost, each until its stream has output_tokens
        tokens when given. Calibration fits the coefficients to these."""
        step = self.step
        if not self.mixes:
            return step.prefill_batch_terms(batch, self.chunk_size_tokens)

        def streams(generated: int) -> bool:
            return output_tokens is None or generated < output_tokens

        work = [step.computed_tokens(prompt, cached) for prompt, cached in batch]
        cached = [prompt - w for (prompt, _), w in zip(batch, work)]
        processed = [0] * len(batch)
        queue = list(range(len(batch)))
        rows: list[tuple[int, int]] = []
        terms: Counter = Counter()
        while queue:
            room = self.chunk_size_tokens - len(rows)
            counts = self.pass_pieces(
                [(work[j] - processed[j], processed[j], cached[j]) for j in queue], room
            )
            if not counts:
                raise ValueError("the batch's own decode rows fill every pass")
            terms += step.pieces_terms(
                (*batch[j], processed[j], count) for j, count in zip(queue, counts)
            )
            if rows:
                kv = sum(prompt - 1 + generated for prompt, generated in rows)
                terms += step.mixed_decode_counts(len(rows), kv)
                terms += step.mixed_attention_terms(sum(counts), kv)
            rows = [
                (p, generated + 1) for p, generated in rows if streams(generated + 1)
            ]
            for j, count in zip(queue, counts):
                processed[j] += count
            finished = [j for j in queue if processed[j] == work[j]]
            rows += [(batch[j][0], 1) for j in finished if streams(1)]
            queue = [j for j in queue if j not in finished]
        return terms

    def to_json(self) -> str:
        data = asdict(self)
        if not self.step.decode_rows_ms:
            # Only an engine whose decode steps were measured by count has them.
            del data["step"]["decode_rows_ms"]
        return json.dumps(data, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Profile:
        data = json.loads(text)
        return cls(
            step=StepModel(**data.pop("step")),
            slo=SLO(**data.pop("slo")),
            provider=Provider(**data.pop("provider")),
            tail_tokens=tuple(data.pop("tail_tokens", ())),
            **data,
        )

    def write(self, path: Path) -> None:
        path.write_text(self.to_json() + "\n")

    @classmethod
    def read(cls, path: Path) -> Profile:
        return cls.from_json(path.read_text())
