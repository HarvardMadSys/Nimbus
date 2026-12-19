"""Calibration: measure the engine a host fronts and write the profile it serves
with. The host gives the engine as it reaches it (Engine); calibration decides what
to send and reads the times, and opens no connection of its own.

    profile = await calibrate(engine, model, vocab_size, "coding", seed=None, out=path)

Run it against the engine and flags the host will serve with, launched for the
workload it will serve, and with no other traffic. An existing profile keeps its
SLO and provider, and must be for the same workload; a new one gets the TPOT, and
an empty TTFT budget and provider for the operator to fill in. Everything is timed
at the host, on the clock its plans run on, through the client and the completions
endpoint it serves with, so the method works for any engine and the fitted
intercepts hold the host's dispatch lag.

1. Limits: read the engine's KV pool, context, caps, chunk size, whether it mixes
   decodes into prefill passes, and the decode steps it runs ahead of the host,
   and check its contract. The model's context, which bounds a request on either
   route, comes from the model's configuration unless an existing profile sets it.
2. Sweep (Calibrator.measure): run each case of the workload's sweep that fits
   (Calibrator.admits), a batch size, prompt length, and cached share, as one
   static batch sent together, four times, the first a warm-up, a batch size past
   the running-request cap at the cap. Then run each batch size once more with
   prompts that fill the KV pool's share or the context, for its decode steps
   alone. On an engine whose decode step is no line in its residents, as
   llama.cpp's (Engine.decode_by_rows), also run each resident count of the
   sweep's decode rows with prompts of a usual length, four times, for the step
   at that count (Calibrator.measure_decode_rows). On an engine that mixes, also run each
   count and prompt length of
   residents, requests that decode while a probe prompt prefills over several
   passes, four times, counts past the running-request cap at the cap less one.
   There, the decode runs and the residents plant their prompts first, all but
   their last PLANT_TAIL_TOKENS, for one token each, then send them whole, so
   the streams start decoding within a few passes of each other rather than
   through each other's whole prefill, whose prompt tokens, on an engine whose
   mixed passes attend over the KV of every request in them as llama.cpp's do,
   would cost the square of the batch's tokens. Every run starts from an empty
   cache (Calibrator.empty), so its prompts take their places in the order sent:
   on such an engine a prompt pays for the KV of the requests beside it only as
   far as their cells come before its own in the pool, and the sweep measures
   the costlier case, which plans must hold for.
3. Timing: a run's prefill lasts until its last first token, and each later pass
   while every stream decodes is a decode step (Calibrator.run_case). Mixing, a
   resident's token intervals while the probe prefills are the probe's passes,
   counted back from its first token, and a run whose passes are not those the
   host plans is discarded (Calibrator.run_mixed).
4. Fit (Calibrator.fit_rows): fit the step model to each case's median run, by
   nonnegative least squares on relative error: prefill and decode to the batches
   that ran no mixed passes, decode to the decode runs too, as a line in the
   residents, and, where the engine's step is none, also as a point at each
   resident count measured, from the runs timed for it and the decode runs
   alone, which the step model then reads the step off (fit_decode), then what
   decoding the
   residents adds to a pass beyond its prompt piece to the probes' middle passes.
   On an engine whose passes follow its slots or split prompts' tails, where few
   batches run unmixed, decode to the decode steps, and the rest at once to every
   batch's prefill as its passes run and to the probes' middle passes
   (fit_passes).
5. Margins (Calibrator.margins): the 95th percentile of each case's error under a
   fit that left the case out: prefill over the batches that ran no mixed passes,
   decode over the decode steps the fit predicts within the TPOT, the only ones a
   plan keeps on pace without slack (every step if none is), and mixed over the
   probes' middle passes.
   Through the passes, a batch whose prompts decoded beside each other, which the
   host never sends such an engine, sets no margin.
6. Validation (Calibrator.validate): predict live holdout cases off the grid,
   mixed ones too on an engine that mixes, each run three times and judged by its
   median run, since where the engine places a prompt's cells can change a mixed
   pass severalfold between identical runs; pass on a median error within 15%,
   recording the points the margins leave uncovered, and, where the decode step
   was measured by resident count, how far the decode points lie from it, counts
   off the grid among them, against a target of 5%; on an engine that mixes, a
   mixed holdout must also show the engine's passes. When the fit goes through
   the passes, a deep mixed holdout, whose residents hold half the KV pool's
   share, far past every case, records how the fit extrapolates to a full engine
   without counting toward the verdict (Calibrator.deep_mixed_holdout).
7. Output: every run as a row beside the profile,
   onprem-coding-prefill-prio.measurements.jsonl for onprem-coding-prefill-prio.json,
   in SGLang's one_batch format (Row), and the profile only
   if validation passed; otherwise any previous profile stays and calibration
   ends with an error. `rows_file` fits a file's rows instead of the sweep, whether
   calibration or the one_batch benchmark wrote them, and still measures the
   holdouts live, and on an engine that mixes, the mixed runs if the file has
   none. The provenance records what the fit holds for: the model, the engine's
   release, settings, and accelerator, the attention layout, the sweep, the runs
   and skipped cases, the residuals, and the validation result. On an engine that
   mixes, it adds a guide to the pass size the engine fixes at launch
   (pass_sizes): for one running request holding no KV (light) and for the
   running cap with the KV pool's share full (heavy), how long a full pass of the
   launched size takes (launched_pass_ms) and the largest pass, decode rows
   included, within one TPOT (largest_within_tpot).
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import logging
import math
import random
import statistics
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import orjson

from llm_nimbus.profile import SLO, Profile, Provider, StepModel

log = logging.getLogger("llm_nimbus.calibrate")


class Usage(Protocol):
    """A stream's usage, where the engine reports one."""

    @property
    def cached_tokens(self) -> int: ...


class Chunk(Protocol):
    """One event of a completion's stream, as the host's client read it."""

    @property
    def arrived_ms(self) -> float:
        """When it arrived, on the client's clock."""

    @property
    def usage(self) -> Usage | None: ...

    def tokens(self, counted: int) -> int:
        """The tokens it carries, given those counted before it."""


class Client(Protocol):
    """The host's client to the engine: the clock its plans run on, and the streams
    it serves with."""

    def now_ms(self) -> float: ...

    def stream(self, path: str, body: Mapping[str, Any]) -> AsyncIterator[Chunk]:
        """POST a streaming request and yield its events as they arrive."""

    async def aclose(self) -> None: ...


class Engine(Protocol):
    """The engine as the host reaches it: what calibration asks of it, each as the
    host does it when it serves."""

    name: str
    upstream: Client
    # Whether a decode step is measured at each resident count, where it is no
    # line in its residents (StepModel.decode_rows_ms).
    decode_by_rows: bool

    async def info(self) -> dict[str, Any]:
        """The engine's configuration."""

    def read_back(self, info: Mapping[str, Any], profile: Profile) -> Profile:
        """The profile with the limits the engine actually has."""

    def problems(self, info: Mapping[str, Any]) -> list[str]:
        """Settings that break the contract."""

    def warnings(self, info: Mapping[str, Any], profile: Profile) -> list[str]:
        """Settings that cost accuracy or reuse rather than break the contract."""

    async def describe(self, info: Mapping[str, Any]) -> dict[str, Any]:
        """The engine's release, settings, and accelerator, for the provenance."""

    async def flush(self) -> bool:
        """Empty the engine's cache; False if the engine refused."""

    def claim(self, request_id: str, ids: Sequence[int]) -> int:
        """The prompt's cached prefix, kept for the request until it is sent."""

    async def acquire(self, request_id: str, ids: Sequence[int]) -> dict[str, Any]:
        """Fields the request's body needs, once the engine has room for it."""

    def release(self, request_id: str, prefilled: bool = False) -> None:
        """The request is done with the engine."""


# The median holdout error validation tolerates.
VALIDATION_MEDIAN_ERROR = 0.15
# Margins are this quantile of the fit residuals.
MARGIN_QUANTILE = 0.95
# A case uses at most this share of the KV pool.
KV_SHARE = 0.85
# On an engine that mixes, a planted prompt is sent whole with this many tokens
# past what was planted, few enough that a batch's tails prefill in a pass or two.
PLANT_TAIL_TOKENS = 32
# Validation ignores overruns below the clock's resolution.
RESOLUTION_MS = 1e-6
# Where a decode step is measured by resident count: the decode steps each run
# times at least, and how far a holdout's step may lie from the prediction, which
# validation records.
DECODE_ROWS_STEPS = 64
DECODE_ROWS_ERROR = 0.05
UNKNOWN = 1 << 40
# A new profile's provider, which the operator fills in before serving, and its
# SLOs: the TPOT, and a TTFT budget to fill in with the provider.
NO_PROVIDER = Provider(0.0, 0.0, 0.0, 0.0, 0.0)
NEW_SLO = SLO(
    ttft_fixed_ms=0.0, ttft_per_token_ms=0.0, ttft_threshold_tokens=0, tpot_ms=50.0
)
# A probe's pass shows in a resident's tokens as an interval longer than this many
# decode steps plus the slack.
LONG_STEPS = 2.0
LONG_SLACK_MS = 1.0
# A flush the engine refuses between runs is retried this often, this far apart.
FLUSH_TRIES = 20
FLUSH_WAIT_S = 0.5


class CalibrationError(RuntimeError):
    """Too few measurements to fit, or the fit failed validation."""


@dataclass(frozen=True, slots=True)
class Sweep:
    """The cases one workload class is measured at: every combination of batch size,
    prompt length, and cached share whose prompts total at most the longest prompt
    and fit the engine's limits, each streaming output_len tokens and run repeats
    times, the first run a warm-up. Holdouts are uncached (batch size, prompt
    length) cases off the grid. Each batch size whose decode steps can hold more KV
    than those cases give them also runs once as a decode case, with prompts that
    fill the KV pool's share or the context (Calibrator.decode_case).

    On an engine that mixes, every (residents, resident prompt length) case whose
    resident prompts total at most the longest prompt also runs repeats times: the
    residents decode while a probe prompt prefills in probe_chunks passes. Mixed
    holdouts are such cases off the grid, each run mixed_holdout_runs times, and
    through the passes, one deeper than every case that validation records alone
    (Calibrator.deep_mixed_holdout). Resident counts past the running-request cap
    run at the cap less the probe.

    On an engine whose decode step is no line in its residents
    (Engine.decode_by_rows), each resident count in decode_rows also runs repeats
    times with prompts of decode_row_len tokens, for the step at that count, and
    each count in decode_row_holdouts, off that grid, mixed_holdout_runs times as
    a holdout. The length is a usual prompt's for the workload: on llama.cpp a
    step with prompts of a few hundred tokens runs about a millisecond a resident
    under one with prompts of a thousand and more, beyond what their KV adds, so
    the points are measured where requests are."""

    batch_sizes: tuple[int, ...]
    input_lens: tuple[int, ...]
    cached_shares: tuple[float, ...]
    output_len: int
    repeats: int
    holdouts: tuple[tuple[int, int], ...]
    residents: tuple[int, ...] = ()
    resident_lens: tuple[int, ...] = ()
    probe_chunks: int = 4
    mixed_holdouts: tuple[tuple[int, int], ...] = ()
    mixed_holdout_runs: int = 3
    decode_rows: tuple[int, ...] = ()
    decode_row_len: int = 0
    decode_row_holdouts: tuple[int, ...] = ()


# Long prompts, where errors are largest in milliseconds, get several lengths near
# the top of each sweep's range.
CHAT_SWEEP = Sweep(
    batch_sizes=(1, 4, 16, 64, 128),
    input_lens=(
        256,
        1_024,
        4_096,
        8_192,
        12_288,
        16_384,
        24_576,
        28_672,
        32_768,
        49_152,
        65_536,
    ),
    cached_shares=(0.0, 0.75),
    output_len=32,
    repeats=4,
    holdouts=((1, 2_048), (2, 12_288), (4, 10_240), (8, 2_048), (32, 512)),
    residents=(1, 4, 16, 64, 128),
    resident_lens=(512, 8_192, 16_384),
    mixed_holdouts=((2, 4_096), (8, 6_144), (32, 1_024)),
    # Every count through llama.cpp's switch of kernels past 8 rows, then wider.
    decode_rows=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64),
    decode_row_len=2_048,
    decode_row_holdouts=(11, 14, 20, 40),
)
CODING_SWEEP = Sweep(
    batch_sizes=(1, 4, 8, 16, 32),
    input_lens=(4_096, 16_384, 65_536, 98_304, 131_072, 163_840, 200_000, 245_760),
    cached_shares=(0.0, 0.98),
    output_len=32,
    repeats=4,
    holdouts=((1, 32_768), (1, 81_920), (2, 49_152), (4, 40_960), (8, 12_288)),
    residents=(1, 4, 16, 32),
    resident_lens=(4_096, 16_384, 49_152),
    mixed_holdouts=((2, 16_384), (4, 32_768), (8, 8_192)),
    decode_rows=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32),
    decode_row_len=8_192,
    decode_row_holdouts=(11, 14, 20),
)
WORKLOAD_SWEEPS = {"chat": CHAT_SWEEP, "coding": CODING_SWEEP}


@dataclass(slots=True, kw_only=True)
class Row:
    """One run of a case, in the format SGLang's one_batch benchmark writes: a batch
    of batch_size prompts of input_len tokens streaming output_len tokens, with
    latencies in seconds. The fields from cached_len on are this module's own, and
    rows the benchmark wrote take their defaults. A mixed run is its probe's: one
    prompt streaming one token, with the residents that decoded meanwhile and the
    latency of each of its passes."""

    run_name: str = ""
    batch_size: int
    input_len: int
    output_len: int
    prefill_latency: float
    median_decode_latency: float | None = None
    cached_len: int = 0
    # warmup | fit | holdout | discarded, or decode for a run timed for its decode
    # steps alone.
    phase: str = "fit"
    decode_latencies: list[float] = field(default_factory=list)
    # The KV tokens each listed decode step attended, where measured.
    decode_kv: list[float] = field(default_factory=list)
    predicted_prefill_latency: float | None = None
    predicted_decode_latency: float | None = None
    # Whether the engine mixed decodes into prefill passes during the run.
    mixing: bool = False
    # Mixed runs: the residents and their prompt length, and each of the probe's
    # passes, its latency and the KV tokens its residents attended.
    residents: int = 0
    resident_len: int = 0
    pass_latencies: list[float] = field(default_factory=list)
    pass_kv_tokens: list[int] = field(default_factory=list)
    predicted_pass_latencies: list[float] | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Row:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in names})

    @property
    def prompts(self) -> list[tuple[int, int]]:
        return [(self.input_len, self.cached_len)] * self.batch_size

    @property
    def kv_tokens(self) -> float:
        """KV the median decode step attends: as measured, or every prompt and half
        the output."""
        if self.decode_kv:
            return statistics.median(self.decode_kv)
        return self.batch_size * (self.input_len - 1 + self.output_len // 2)

    def decode_steps(self) -> list[tuple[float, float]]:
        """Each listed decode step's attended KV and latency in milliseconds, where
        step k finds every resident holding its prompt and k tokens unless its KV
        was measured; or the median step's, when none is listed."""
        if not self.decode_latencies:
            return [(self.kv_tokens, 1e3 * self.median_decode_latency)]
        kv = self.decode_kv or [
            self.batch_size * (self.input_len - 1 + k)
            for k in range(1, len(self.decode_latencies) + 1)
        ]
        return [
            (tokens, 1e3 * latency)
            for tokens, latency in zip(kv, self.decode_latencies)
        ]


def case_of(row: Row) -> tuple[int, ...]:
    return (
        row.batch_size,
        row.input_len,
        row.output_len,
        row.cached_len,
        row.residents,
        row.resident_len,
    )


def case_medians(rows: Sequence[Row]) -> list[Row]:
    """One row per batch case, with the median prefill and decode latencies of its
    runs, so a run the host's clock caught in a stall cannot move the fit."""
    cases: dict[tuple[int, ...], list[Row]] = {}
    for r in rows:
        cases.setdefault(case_of(r), []).append(r)
    medians = []
    for (batch_size, input_len, output_len, cached_len, *_), runs in cases.items():
        decoded = [r for r in runs if r.median_decode_latency is not None]
        decode = [r.median_decode_latency for r in decoded]
        medians.append(
            Row(
                batch_size=batch_size,
                input_len=input_len,
                output_len=output_len,
                cached_len=cached_len,
                prefill_latency=statistics.median(r.prefill_latency for r in runs),
                median_decode_latency=statistics.median(decode) if decode else None,
                decode_kv=[statistics.median(r.kv_tokens for r in decoded)]
                if decoded
                else [],
                mixing=runs[0].mixing,
            )
        )
    return medians


def read_rows(path: Path) -> list[Row]:
    return [
        Row.from_json(orjson.loads(line))
        for line in path.read_bytes().splitlines()
        if line.strip()
    ]


def write_rows(path: Path, rows: Sequence[Row]) -> None:
    with path.open("wb") as handle:
        for row in rows:
            handle.write(orjson.dumps(asdict(row)) + b"\n")


def measurements_path(profile_path: Path) -> Path:
    return profile_path.with_name(profile_path.stem + ".measurements.jsonl")


@dataclass(slots=True)
class Stream:
    sent_ms: float
    token_ms: list[float]
    cached_tokens: int


# Fitting -----------------------------------------------------------------------------


def fit_nonnegative(
    design: np.ndarray,
    observed: np.ndarray,
    scale: np.ndarray | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Least squares on relative error, each row divided by its scale, by default
    its observation, so a 10 ms shape counts as much as a 1 s one, with every
    coefficient at least zero: the most negative coefficient is fixed at zero and
    the rest refitted until none is negative. Columns of zeros get zero. A row's
    offset, the part of its observation another fit already times, comes off
    first."""
    weights = 1.0 / np.maximum(observed if scale is None else scale, 1e-9)
    design = design * weights[:, None]
    observed = (observed if offset is None else observed - offset) * weights
    columns = [j for j in range(design.shape[1]) if np.any(design[:, j])]
    coefficients = np.zeros(design.shape[1])
    while columns:
        subset = design[:, columns]
        scale = np.abs(subset).max(axis=0)
        solution = np.linalg.lstsq(subset / scale, observed, rcond=None)[0] / scale
        if np.all(solution >= 0):
            coefficients[columns] = solution
            break
        columns.pop(int(np.argmin(solution)))
    return coefficients


def prefill_design(rows: Sequence[Row], chunk: int | None) -> np.ndarray:
    """Rows of the prefill model: batch overhead, computed tokens, attention work,
    extra chunks, prompts, and reused prefix tokens."""
    design = []
    for r in rows:
        computed = StepModel.computed_tokens(r.input_len, r.cached_len)
        reused = r.input_len - computed
        total = r.batch_size * computed
        design.append(
            [
                1.0,
                total,
                r.batch_size * (r.input_len**2 - reused**2),
                max(0, -(-total // chunk) - 1) if chunk else 0,
                r.batch_size,
                r.batch_size * reused,
            ]
        )
    return np.array(design, dtype=float)


def fit_prefill(rows: Sequence[Row], chunk: int | None) -> dict[str, float]:
    observed = np.array([1e3 * r.prefill_latency for r in rows])
    c = fit_nonnegative(prefill_design(rows, chunk), observed)
    return {
        "prefill_batch_overhead_ms": float(c[0]),
        "prefill_token_work_ms": float(c[1]),
        "prefill_attention_work_ms": float(c[2]),
        "prefill_chunk_overhead_ms": float(c[3]),
        "prefill_request_ms": float(c[4]),
        "prefill_cached_token_ms": float(c[5]),
    }


def fit_decode(rows: Sequence[Row], by_rows: bool = False) -> dict[str, Any]:
    """A decode step's coefficients: its overhead, work per resident, and work per
    attended KV token, a line in the residents. by_rows, for an engine whose step
    is no such line (Engine.decode_by_rows), the step's cost before KV is fitted
    at each resident count the rows ran, as StepModel.decode_rows_ms holds it,
    with one cost per KV token for all, and the line is fitted at that cost per KV
    token, for whoever reads a line."""
    observed = np.array([1e3 * r.median_decode_latency for r in rows])
    if not by_rows:
        design = np.array([[1.0, r.batch_size, r.kv_tokens] for r in rows], dtype=float)
        return dict(zip(DECODE_TERMS, map(float, fit_nonnegative(design, observed))))
    counts = sorted({r.batch_size for r in rows})
    design = np.array(
        [[*(float(r.batch_size == c) for c in counts), r.kv_tokens] for r in rows]
    )
    *points, kv_ms = map(float, fit_nonnegative(design, observed))
    kv = np.array([kv_ms * r.kv_tokens for r in rows])
    line = np.array([[1.0, r.batch_size] for r in rows], dtype=float)
    overhead_ms, row_ms = map(float, fit_nonnegative(line, observed, offset=kv))
    return {
        "decode_step_overhead_ms": overhead_ms,
        "decode_token_work_ms": row_ms,
        "decode_kv_attention_work_ms": kv_ms,
        "decode_rows_ms": tuple(zip(counts, points)),
    }


# The step model's coefficients a decode step times, what decoding adds to a pass
# that also prefills, and the coefficients a batch's passes time.
DECODE_TERMS = (
    "decode_step_overhead_ms",
    "decode_token_work_ms",
    "decode_kv_attention_work_ms",
)
MIXED_TERMS = (
    "mixed_decode_overhead_ms",
    "mixed_decode_token_work_ms",
    "mixed_decode_kv_attention_work_ms",
)
PASS_TERMS = (
    "prefill_batch_overhead_ms",
    "prefill_token_work_ms",
    "prefill_attention_work_ms",
    "prefill_chunk_overhead_ms",
    "prefill_request_ms",
    "prefill_cached_token_ms",
    "mixed_attention_work_ms",
    *MIXED_TERMS,
)


def fit_passes(
    rows: Sequence[Row], engine: Profile, probes: Sequence[Row] = ()
) -> dict[str, float]:
    """The prefill coefficients, what decoding adds to a pass that also prefills,
    and the attention of prompt tokens over the KV of requests decoding beside
    them, for the time each row's batch takes to its last first token, its passes
    as the engine's profile runs them (Profile.block_terms), prompts that finish
    early decoding in the passes after until their streams end, and for each
    middle pass of the probes, a prompt's piece beside residents, as the host
    sends them. With no pass that decoded beside a prompt, nothing measured the
    mixed decode cost, which is left out."""
    counted = dataclasses.replace(engine, step=MIXED_ZERO_STEP)
    terms = [counted.block_terms(r.prompts, r.output_len) for r in rows]
    observed = [1e3 * r.prefill_latency for r in rows]
    step = counted.step
    for probe, done, count, kv, took in middle_passes(probes, engine):
        pass_terms = step.pieces_terms([(probe.input_len, 0, done, count)])
        pass_terms += step.mixed_decode_counts(probe.residents, kv)
        pass_terms += step.mixed_attention_terms(count, kv)
        terms.append(pass_terms)
        observed.append(took)
    design = np.array([[t[name] for name in PASS_TERMS] for t in terms], dtype=float)
    observed = np.array(observed)
    fitted = dict(zip(PASS_TERMS, map(float, fit_nonnegative(design, observed))))
    if not any(t["mixed_decode_overhead_ms"] for t in terms):
        for name in MIXED_TERMS:
            del fitted[name]
    return fitted


def probe_pieces(
    profile: Profile, residents: int, prompt: int
) -> list[tuple[int, int]]:
    """An uncached probe prompt's piece in each pass beside residents, as (work
    tokens done before, work tokens now), as the engine's passes take them
    (Profile.pass_pieces): the chunk size less a row per resident, the first in
    whole pages, until it is done."""
    room = profile.chunk_size_tokens - residents
    pieces, done = [], 0
    while done < prompt:
        counts = profile.pass_pieces([(prompt - done, done, 0)], room)
        if not counts:
            break
        pieces.append((done, counts[0]))
        done += counts[0]
    return pieces


def middle(passes: Sequence[Any]) -> Sequence[Any]:
    """A probe's passes but its first and last: the first also holds the probe's
    admission, which delays the residents' tokens around it, and the last's piece
    pays the batch overhead, which holds the dispatch lag a pass's interval does
    not."""
    return passes[1:-1]


def mixed_design(
    rows: Sequence[Row], step: StepModel, engine: Profile
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each mixed case's middle passes, at their medians over the case's runs: the
    residents' terms (one, residents, attended KV tokens), what the pass took
    beyond its prompt piece under the step model, and what it took, in
    milliseconds."""
    design, excess, observed = [], [], []
    for probe, done, count, kv, took in middle_passes(rows, engine):
        piece = step.pieces_ms([(probe.input_len, 0, done, count)])
        design.append([1.0, probe.residents, kv])
        excess.append(took - piece)
        observed.append(took)
    return np.array(design, dtype=float), np.array(excess), np.array(observed)


def middle_passes(
    rows: Sequence[Row], engine: Profile
) -> Iterator[tuple[Row, int, int, float, float]]:
    """Each mixed case's middle passes, at their medians over the case's runs: a run
    of the case, the probe's work tokens done before the pass and in it, the KV
    tokens its residents attended, and what it took, in milliseconds."""
    cases: dict[tuple[int, ...], list[Row]] = {}
    for r in rows:
        cases.setdefault(case_of(r), []).append(r)
    for runs in cases.values():
        probe = runs[0]
        pieces = probe_pieces(engine, probe.residents, probe.input_len)
        for k, (done, count) in middle(list(enumerate(pieces))):
            took = 1e3 * statistics.median(r.pass_latencies[k] for r in runs)
            kv = statistics.median(r.pass_kv_tokens[k] for r in runs)
            yield probe, done, count, kv, took


def fit_mixed(
    rows: Sequence[Row], step: StepModel, engine: Profile
) -> dict[str, float]:
    design, excess, observed = mixed_design(rows, step, engine)
    return dict(zip(MIXED_TERMS, map(float, fit_nonnegative(design, excess, observed))))


def quantile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.array(values, dtype=float), q))


def summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "count": len(values),
        "p50": round(quantile(values, 0.5), 3),
        "p95": round(quantile(values, 0.95), 3),
        "max": round(max(values), 3),
    }


def judge(
    points: Sequence[tuple[str, str, float, float, float]],
) -> tuple[list[float], list[str]]:
    """Each validation point's relative error, given as (kind, case, observed ms,
    predicted ms, margin ms), and those its prediction plus margin leaves
    uncovered, described."""
    errors, uncovered = [], []
    for kind, case, observed_ms, predicted_ms, margin_ms in points:
        errors.append(abs(observed_ms - predicted_ms) / predicted_ms)
        if observed_ms > predicted_ms + margin_ms + RESOLUTION_MS:
            uncovered.append(
                f"{kind} {case}: "
                f"{observed_ms:.1f} ms over {predicted_ms:.1f} + {margin_ms:.1f}"
            )
    return errors, uncovered


def full_pass_ms(
    profile: Profile, tokens: int, running: int, kv_tokens: int, prompt: int
) -> float:
    """A pass of tokens, decode rows included, as the profile plans it beside running
    requests holding kv_tokens: a piece halfway into a prompt of prompt tokens,
    with the pass's overhead, the rows' mixed decode cost and margin, and the
    piece's attention over their KV."""
    step = profile.step
    piece = max(0, tokens - running)
    return (
        step.pieces_ms([(prompt, 0, prompt // 2, piece)])
        + profile.mixed_decode_ms(running, kv_tokens)
        + step.mixed_attention_ms(piece, kv_tokens)
    )


def largest_pass(
    profile: Profile, running: int, kv_tokens: int, prompt: int
) -> int | None:
    """The most tokens a full pass (full_pass_ms) can carry within one TPOT, at most
    a piece of half the prompt; None when not one prompt token fits."""
    tpot = profile.slo.tpot_ms
    low, high = running + 1, running + prompt // 2
    if full_pass_ms(profile, low, running, kv_tokens, prompt) > tpot:
        return None
    while low < high:
        middle = (low + high + 1) // 2
        if full_pass_ms(profile, middle, running, kv_tokens, prompt) <= tpot:
            low = middle
        else:
            high = middle - 1
    return low


def pass_sizes(profile: Profile, prompt: int) -> dict[str, Any]:
    """A guide to the pass size, which the engine fixes at launch: on an engine that
    mixes, the largest full pass within one TPOT, and how long a full pass of the
    launched size takes, its piece halfway into a prompt of prompt tokens, beside
    one running request holding no KV and beside the running cap with the KV
    pool's share full, or every running request's whole context where that is
    less. Larger passes run a prompt in fewer passes, while each running request
    gets one token per pass, so the two loads bracket the size to launch with.
    Empty on an engine that prefills first, whose running requests pause for a
    whole prefill whatever its chunks."""
    if not profile.mixes:
        return {}
    loads = {"light": (1, 0)}
    if profile.max_running_requests:
        cap = profile.max_running_requests
        kv = min(
            int(KV_SHARE * profile.kv_capacity_tokens), cap * profile.context_tokens
        )
        loads["heavy"] = (cap, kv)
    guide: dict[str, Any] = {
        "tpot_ms": profile.slo.tpot_ms,
        "launched": profile.chunk_size_tokens,
        "prompt_tokens": prompt,
    }
    for name, (running, kv) in loads.items():
        launched = full_pass_ms(profile, profile.chunk_size_tokens, running, kv, prompt)
        guide[name] = {
            "running": running,
            "kv_tokens": kv,
            "launched_pass_ms": round(launched, 1),
            "largest_within_tpot": largest_pass(profile, running, kv, prompt),
        }
    return guide


ZERO_STEP = StepModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
# One whose mixed decode cost counts as measured, so a batch's terms name it.
MIXED_ZERO_STEP = dataclasses.replace(ZERO_STEP, **dict.fromkeys(MIXED_TERMS, 0.0))


# The run ----------------------------------------------------------------------------


class Calibrator:
    """Runs the sweep against one engine, or reads its rows from a file, then fits,
    validates on holdout cases measured live, and assembles the profile."""

    def __init__(
        self,
        engine: Engine,
        model: str,
        vocab_size: int,
        workload: str,
        *,
        sweep: Sweep | None = None,
        layout: dict[str, Any] | None = None,
        rows_file: Path | None = None,
    ) -> None:
        self.engine = engine
        self.local = engine.upstream
        self.model = model
        self.vocab_size = vocab_size
        self.workload = workload
        self.sweep = sweep or WORKLOAD_SWEEPS[workload]
        self.layout = layout or {"layout": "unknown"}
        self.rows_file = rows_file
        # Holdouts are measured afresh, so a file's own are dropped.
        self.rows = (
            [r for r in read_rows(rows_file) if r.phase != "holdout"]
            if rows_file
            else []
        )
        # Unseeded, so no run resends a prompt an earlier run left in the cache.
        self.rng = random.Random()
        self.skipped: list[str] = []
        self.info: dict[str, Any] = {}
        self.started_ms = 0.0
        self.pool = self.context = UNKNOWN
        self.cap: int | None = None
        self.chunk: int | None = None
        # The engine's limits as read back, whether it mixes, and whether its passes
        # follow its slots or split prompts' tails, so the fit goes through every
        # batch's passes.
        self.engine_profile: Profile | None = None
        self.mixing = False
        self.by_passes = False
        # Requests sent, which name the requests the engine places.
        self.sent = 0

    async def run(self, seed: Profile | None) -> Profile:
        """Measure the sweep unless rows came from a file, fit, validate, and
        assemble the profile; its provenance says whether validation passed."""
        limits = await self.attach(seed)
        log.info(
            "calibrating %s on %s: pool %d tokens, context %d, running cap %s, "
            "chunk %s, %s, layout %s",
            self.model,
            self.engine.name,
            self.pool,
            self.context,
            self.cap,
            self.chunk,
            "mixed passes" if self.mixing else "prefill first",
            self.layout.get("layout"),
        )
        if not self.probes:
            self.rows = [r for r in self.rows if not r.residents]
        if self.rows_file is None:
            await self.measure()
        elif self.probes and not any(r.residents for r in self.rows):
            await self.measure_mixed()
        if self.rows_file is not None and not any(map(self.decode_rows_run, self.rows)):
            await self.measure_decode_rows()
        step = self.fit()
        margins, residuals = self.margins(step)
        validation = await self.validate(step, margins)
        described = await self.engine.describe(self.info)
        return self.assemble(
            seed, limits, step, margins, residuals, validation, described
        )

    async def attach(self, seed: Profile | None) -> Profile:
        """Read the engine's limits over the seed's and take them as the engine the
        runs go to, so single runs (run_case, run_mixed) can be measured without the
        sweep; returns the limits.

        Raises:
            CalibrationError: The engine reports no pool or context and the seed has
                none, or it cannot be calibrated as launched.
        """
        self.started_ms = self.local.now_ms()
        self.info = await self.engine.info()
        limits = self.limits(seed)
        problems = self.engine.problems(self.info)
        if problems:
            raise CalibrationError("; ".join(problems))
        for warning in self.engine.warnings(self.info, limits):
            log.warning("engine contract: %s", warning)
        self.engine_profile = limits
        self.pool = limits.kv_capacity_tokens
        self.context = limits.context_tokens
        self.cap = limits.max_running_requests
        self.chunk = limits.chunk_size_tokens
        self.mixing = limits.mixes
        self.by_passes = limits.mixes and (
            limits.slot_order or bool(limits.tail_tokens)
        )
        return limits

    def limits(self, seed: Profile | None) -> Profile:
        """The engine's pool, context, running cap, and chunk size, read back over
        the seed's values."""
        base = seed or Profile(
            name=self.model,
            workload=self.workload,
            step=ZERO_STEP,
            slo=NEW_SLO,
            provider=NO_PROVIDER,
            kv_capacity_tokens=UNKNOWN,
            context_tokens=UNKNOWN,
        )
        limits = self.engine.read_back(self.info, base)
        if limits.kv_capacity_tokens >= UNKNOWN or limits.context_tokens >= UNKNOWN:
            raise CalibrationError(
                "the engine reports no KV pool or context; pass a seed profile "
                "with kv_capacity_tokens and context_tokens"
            )
        return limits

    def elapsed_s(self) -> float:
        return (self.local.now_ms() - self.started_ms) / 1_000

    @property
    def probes(self) -> bool:
        """Whether the mixed sweep runs: the engine mixes, and can run a request
        beside a probe."""
        return self.mixing and (self.cap is None or self.cap > 1)

    def resident_count(self, residents: int) -> int:
        """A count of residents the engine can run beside a probe: past the
        running-request cap, the cap less one."""
        return residents if self.cap is None else min(residents, self.cap - 1)

    # The sweep ------------------------------------------------------------------

    def admits(self, batch_size: int, input_len: int) -> bool:
        """Whether a case's prompts total at most the sweep's longest prompt, since
        margins are absolute and the largest batches would set them for every
        batch, and its streams fit the context, the running-request cap, and the
        KV pool."""
        tokens = input_len + self.sweep.output_len
        return (
            batch_size * input_len <= max(self.sweep.input_lens)
            and tokens <= self.context
            and (self.cap is None or batch_size <= self.cap)
            and batch_size * tokens <= KV_SHARE * self.pool
        )

    async def measure(self) -> None:
        """Every case the engine admits, repeats times, the first run a warm-up,
        since the engine's first requests at a shape compile kernels. Batch sizes
        past the running-request cap run at the cap, which bounds every batch the
        host can send. Then each batch size's decode case, once, its prompts
        planted on an engine that mixes, and there, the mixed cases."""
        sweep = self.sweep
        batch_sizes = sorted({min(b, self.cap or b) for b in sweep.batch_sizes})
        for batch_size, input_len in itertools.product(batch_sizes, sweep.input_lens):
            if not self.admits(batch_size, input_len):
                self.skipped.append(f"{batch_size} x {input_len}")
                continue
            for share in sweep.cached_shares:
                planted = int(share * input_len)
                for repeat in range(sweep.repeats):
                    phase = "warmup" if repeat == 0 and sweep.repeats > 1 else "fit"
                    await self.run_case(batch_size, input_len, planted, phase)
        for batch_size in batch_sizes:
            case = self.decode_case(batch_size)
            if case is not None:
                prompt, output = case
                planted = self.planted(prompt) if self.mixing else 0
                await self.run_case(batch_size, prompt, planted, "decode", output)
        await self.measure_decode_rows()
        if self.probes:
            await self.measure_mixed()

    def decode_rows_case(self, rows: int) -> tuple[int, int] | None:
        """The prompt length and output of a run timed for the decode step at a
        resident count: prompts of the sweep's decode_row_len, each streaming
        DECODE_ROWS_STEPS tokens once every stream decodes; None when the engine
        cannot run that many at once. On an engine that mixes, the prompts are
        sent whole, never planted, so their pieces share passes as those of
        requests that arrive together do: on llama.cpp a decode step then runs a
        tenth and more longer than after prompts cached one by one, with the
        pool's cells in the order such passes leave them, and plans must hold for
        the costlier case. The streams that finish first decode through the
        others' passes, which the output allows for."""
        prompt, output = self.sweep.decode_row_len, DECODE_ROWS_STEPS
        if self.mixing:
            if rows >= self.chunk:
                return None
            passes = self.setup_passes(rows, prompt)
            output += passes + passes // 4
        fits = (
            prompt + output <= self.context
            and (self.cap is None or rows <= self.cap)
            and rows * (prompt + output) <= KV_SHARE * self.pool
        )
        return (prompt, output) if fits else None

    def decode_rows_run(self, row: Row) -> bool:
        """Whether a row is a run timed for the decode step at its resident count."""
        return row.phase == "decode" and row.input_len == self.sweep.decode_row_len

    async def measure_decode_rows(self) -> None:
        """On an engine whose decode step is no line in its residents, each resident
        count of the sweep's decode rows that the engine can run, repeats times, the
        first a warm-up."""
        if not self.engine.decode_by_rows:
            return
        for rows in self.sweep.decode_rows:
            case = self.decode_rows_case(rows)
            if case is None:
                self.skipped.append(f"decode rows {rows}")
                continue
            for repeat in range(self.sweep.repeats):
                phase = "warmup" if repeat == 0 and self.sweep.repeats > 1 else "decode"
                await self.run_case(rows, case[0], 0, phase, case[1])

    def decode_case(self, batch_size: int) -> tuple[int, int] | None:
        """The prompt length and output of the decode case at a batch size: prompts
        that fill the KV pool's share or the context, more KV than the cases whose
        prompts total at most the sweep's longest prompt give a decode step, each
        streaming the sweep's output once every stream decodes. On an engine that
        mixes, the prompts are planted (measure), and the streams whose tails finish
        first decode through the rest of the batch's tails. None when no such
        prompt fits."""
        room = min(self.context, int(KV_SHARE * self.pool) // batch_size)
        output = self.sweep.output_len
        if self.mixing:
            passes = self.setup_passes(batch_size, self.tail_work(room))
            output += passes + passes // 4
        prompt = room - output
        if prompt <= 0 or batch_size * prompt <= max(self.sweep.input_lens):
            return None
        return prompt, output

    def planted(self, prompt: int) -> int:
        """The prefix of a prompt planted first on an engine that mixes: all but its
        last PLANT_TAIL_TOKENS, or none of a prompt that short."""
        return max(0, prompt - PLANT_TAIL_TOKENS)

    def tail_work(self, prompt: int) -> int:
        """The most tokens a planted prompt computes when sent whole: its tail, and
        what the engine's cache, which keeps whole pages, leaves of the last page
        planted."""
        return min(prompt, PLANT_TAIL_TOKENS + self.engine_profile.page_size - 1)

    def setup_passes(self, count: int, work: int) -> int:
        """At most the passes that count prompts, each computing work tokens, take on
        an engine that mixes: one per chunk of their work less a row per prompt,
        and one per split of each."""
        passes = -(-count * work // (self.chunk - count))
        return passes + count * len(self.engine_profile.tail_tokens)

    async def empty(self) -> None:
        """Empty the engine's cache before a run, where the engine can flush, so the
        run's prompts take their places in a pool that holds nothing else, in the
        order sent. llama.cpp's mixed passes read one list of every batched
        request's cells, in the pool's order, as far as the last cell a query can
        see, so a prompt whose cells come after those of the requests decoding
        beside it pays for all their KV, and one placed in a hole before them
        almost none. The host cannot see where the engine places a prompt, so
        its plans must hold for the costlier case, which an empty pool gives every
        prompt sent after its residents; a pool that earlier runs left holes in
        places it anywhere, and the mixed passes' cost then follows the sweep's
        history rather than the case. A refusal, while the engine still holds the
        last run's requests, is retried."""
        for _ in range(FLUSH_TRIES):
            try:
                if await self.engine.flush():
                    return
            except NotImplementedError:
                return
            await asyncio.sleep(FLUSH_WAIT_S)
        raise CalibrationError("the engine kept refusing to flush its cache")

    def prompt(self, tokens: int, prefix: Sequence[int] = ()) -> list[int]:
        ids = list(prefix)
        ids.extend(
            self.rng.randrange(self.vocab_size) for _ in range(tokens - len(ids))
        )
        return ids

    async def complete(
        self,
        ids: list[int],
        max_tokens: int,
        stream: Stream | None = None,
        on_token: Callable[[], None] | None = None,
    ) -> Stream:
        """One completion of exactly max_tokens tokens; every token's arrival,
        filled into stream as it comes, with on_token called after each chunk that
        brings tokens. It goes to the engine as the host sends a request: claimed
        at once, sent with the engine's fields, and released at the end."""
        self.sent += 1
        request_id = f"calibration-{self.sent}"
        self.engine.claim(request_id, ids)
        stream = stream or Stream(0.0, [], 0)
        token_ms = stream.token_ms
        try:
            body = {
                "model": self.model,
                "prompt": ids,
                "max_tokens": max_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                "stream_options": {
                    "include_usage": True,
                    "continuous_usage_stats": True,
                },
                **await self.engine.acquire(request_id, ids),
            }
            stream.sent_ms = self.local.now_ms()
            async for chunk in self.local.stream("/v1/completions", body):
                produced = chunk.tokens(len(token_ms))
                if produced:
                    # A chunk the engine merged carries several steps' tokens:
                    # spread them evenly since the chunk before, so each step
                    # keeps its share.
                    last = token_ms[-1] if token_ms else chunk.arrived_ms
                    share = (chunk.arrived_ms - last) / produced
                    token_ms.extend(last + share * k for k in range(1, produced + 1))
                    if on_token is not None:
                        on_token()
                if chunk.usage is not None:
                    stream.cached_tokens = chunk.usage.cached_tokens
        finally:
            self.engine.release(request_id, prefilled=bool(token_ms))
        if not token_ms:
            raise CalibrationError("the engine returned a completion with no tokens")
        return stream

    async def run_case(
        self,
        batch_size: int,
        input_len: int,
        planted: int,
        phase: str,
        output_len: int | None = None,
    ) -> Row:
        """One run: batch_size prompts of input_len tokens, each extending its own
        prefix of planted tokens, which runs first for one token, sent together and
        streamed for output_len tokens, the sweep's output length unless given. The
        decode steps are the passes after the one that brings the last first token,
        while every stream decodes: on an engine that mixes, prompts that finished
        first are a few tokens ahead and end first. A step's latency is the median
        of its interval across streams, and its KV every stream's prompt and output
        so far. The run starts from an empty cache (empty)."""
        output_len = output_len or self.sweep.output_len
        await self.empty()
        prefixes = [self.prompt(planted) for _ in range(batch_size)]
        if planted:
            await asyncio.gather(*(self.complete(p, 1) for p in prefixes))
        streams = await asyncio.gather(
            *(self.complete(self.prompt(input_len, p), output_len) for p in prefixes)
        )
        sent = min(s.sent_ms for s in streams)
        started = max(s.token_ms[0] for s in streams)
        # A stream's tokens within half a step of the last first token came in the
        # same pass; the stream with the last first token decodes alone after it.
        last = next(s for s in streams if s.token_ms[0] == started)
        gaps = [b - a for a, b in zip(last.token_ms, last.token_ms[1:])]
        window = statistics.median(gaps) / 2 if gaps else 0.0
        ahead = [sum(t <= started + window for t in s.token_ms) for s in streams]
        decode: list[float] = []
        kv: list[int] = []
        for m in range(1, output_len - max(ahead) + 1):
            intervals = [
                s.token_ms[a + m - 1] - s.token_ms[a + m - 2]
                for s, a in zip(streams, ahead)
            ]
            decode.append(statistics.median(intervals) / 1e3)
            kv.append(sum(input_len - 1 + a + m - 1 for a in ahead))
        cached = [s.cached_tokens or len(p) for s, p in zip(streams, prefixes)]
        row = Row(
            run_name=self.model,
            batch_size=batch_size,
            input_len=input_len,
            output_len=output_len,
            prefill_latency=(started - sent) / 1e3,
            median_decode_latency=statistics.median(decode) if decode else None,
            cached_len=round(statistics.mean(cached)),
            phase=phase,
            decode_latencies=decode,
            decode_kv=kv,
            mixing=self.mixing,
        )
        self.rows.append(row)
        log.info(
            "%s %d x %d (%d cached): prefill %.1f ms, decode %s ms",
            phase,
            batch_size,
            input_len,
            row.cached_len,
            1e3 * row.prefill_latency,
            "-"
            if row.median_decode_latency is None
            else f"{1e3 * row.median_decode_latency:.2f}",
        )
        return row

    # The mixed sweep --------------------------------------------------------------

    def probe_passes(self, residents: int) -> int:
        """How many passes a probe fills beside residents: the sweep's probe chunks,
        or as many as the context holds."""
        return min(
            self.sweep.probe_chunks, (self.context - 1) // (self.chunk - residents)
        )

    def probe_start(self, residents: int) -> int:
        """The piece a probe starts with beside residents: the whole pages of the
        chunk size less a row per resident (Profile.pass_pieces), or zero if no
        page fits."""
        room = self.chunk - residents
        counts = self.engine_profile.pass_pieces([(room + 1, 0, 0)], room)
        return counts[0] if counts else 0

    def probe_len(self, residents: int) -> int:
        """A probe that fills its passes exactly: its start, then the chunk size less
        a row per resident in each later pass, so its last pass is as long as the
        others."""
        room = self.chunk - residents
        return self.probe_start(residents) + (self.probe_passes(residents) - 1) * room

    def resident_budget(self, residents: int, resident_len: int) -> int:
        """Tokens each resident streams: enough to decode through the residents'
        tails, their prompts planted (run_mixed), their first tokens, and every pass
        of the probe, with room to spare for the probe's dispatch."""
        setup = self.setup_passes(residents, self.tail_work(resident_len))
        return setup + self.probe_passes(residents) + 64

    def fits_mixed(self, residents: int, resident_len: int) -> bool:
        """Whether a mixed case's probe starts beside its residents and fills at
        least three passes, and its streams fit the context, the running-request
        cap, and the KV pool."""
        if (
            residents >= self.chunk
            or not self.probe_start(residents)
            or self.probe_passes(residents) < 3
        ):
            return False
        tokens = resident_len + self.resident_budget(residents, resident_len)
        return (
            tokens <= self.context
            and (self.cap is None or residents + 1 <= self.cap)
            and residents * tokens + self.probe_len(residents) <= KV_SHARE * self.pool
        )

    def admits_mixed(self, residents: int, resident_len: int) -> bool:
        """Whether a mixed case fits (fits_mixed) and its resident prompts total at
        most the sweep's longest prompt, since margins are absolute and the deepest
        cases would set them for every pass."""
        return residents * resident_len <= max(
            self.sweep.input_lens
        ) and self.fits_mixed(residents, resident_len)

    def deep_mixed_holdout(self) -> tuple[int, int] | None:
        """The deep mixed holdout: the most residents the engine runs beside a probe,
        holding half the KV pool's share between them, or what the context lets
        each hold. Plans beside a full engine reach that KV, far past what the
        mixed cases give the residents, and only the fit through the passes prices
        what a pass there pays for them, so validation runs it there alone and
        records how the fit extrapolates without judging it: there the engine's
        passes also turn on where it placed the prompt's cells. None when it is
        no deeper than the cases, or does not fit."""
        residents = self.resident_count(max(self.sweep.residents, default=0))
        if residents < 1 or residents >= self.chunk:
            return None
        budget = self.resident_budget(residents, self.context)
        resident_len = min(
            int(KV_SHARE * self.pool) // 2 // residents, self.context - budget
        )
        if residents * resident_len <= max(
            self.sweep.input_lens
        ) or not self.fits_mixed(residents, resident_len):
            return None
        return residents, resident_len

    async def measure_mixed(self) -> None:
        """Every mixed case the engine admits, repeats times, the first a warm-up,
        resident counts past the running-request cap at the cap less the probe."""
        sweep = self.sweep
        counts = sorted({self.resident_count(r) for r in sweep.residents})
        for residents, resident_len in itertools.product(counts, sweep.resident_lens):
            if not self.admits_mixed(residents, resident_len):
                self.skipped.append(f"mixed {residents} x {resident_len}")
                continue
            for repeat in range(sweep.repeats):
                phase = "warmup" if repeat == 0 and sweep.repeats > 1 else "fit"
                await self.run_mixed(residents, resident_len, phase)

    async def run_mixed(self, residents: int, resident_len: int, phase: str) -> Row:
        """One mixed run: residents with prompts of resident_len tokens, planted first
        but for their tails, decode, and once each has three tokens, an uncached
        probe that fills the sweep's probe chunks of passes is sent for one token.

        Every pass of the probe ends with a token of every resident, its last with
        the probe's first token, so counting back from the resident token for that
        last pass over the passes the profile plans for the probe, a pass's latency
        is the median across residents of the interval ending at their token for
        it. That token ends the long interval nearest the probe's first token, or,
        on an engine whose passes follow its slots or split prompts' last tokens
        off into short passes of their own, is simply the nearest. A run is
        discarded when some resident has no such token, or the passes so counted
        start before the probe was sent or, but for those short ones, show a pass
        after the first no longer than two decode steps: the engine's passes were
        then not those the host plans, or when a resident ends before every one
        has started, so the engine could not run them all at once.

        The run starts from an empty cache (empty), so the residents' cells come
        first in the pool and the probe's after them, and each probe token attends
        over all of the residents' KV."""
        probe_len = self.probe_len(residents)
        passes = len(probe_pieces(self.engine_profile, residents, probe_len))
        budget = self.resident_budget(residents, resident_len)
        planted = self.planted(resident_len)
        await self.empty()
        prefixes = [self.prompt(planted) for _ in range(residents)]
        if planted:
            await asyncio.gather(*(self.complete(p, 1) for p in prefixes))
        streams = [Stream(0.0, [], 0) for _ in range(residents)]
        ready = asyncio.Event()

        def check() -> None:
            if all(len(s.token_ms) >= 3 for s in streams):
                ready.set()

        tasks = [
            asyncio.create_task(
                self.complete(self.prompt(resident_len, p), budget, s, check)
            )
            for p, s in zip(prefixes, streams)
        ]
        probe = None
        try:
            waiting = asyncio.create_task(ready.wait())
            await asyncio.wait([waiting, *tasks], return_when=asyncio.FIRST_COMPLETED)
            if ready.is_set():
                probe = await self.complete(self.prompt(probe_len), 1)
            else:
                waiting.cancel()
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
        if probe is None:
            log.warning(
                "%d residents x %d: a resident ended before every one had started, "
                "so the engine cannot run them all at once; the run is discarded",
                residents,
                resident_len,
            )
            row = Row(
                run_name=self.model,
                batch_size=1,
                input_len=probe_len,
                output_len=1,
                prefill_latency=0.0,
                phase="discarded",
                mixing=True,
                residents=residents,
                resident_len=resident_len,
            )
            self.rows.append(row)
            return row
        latencies, kv_tokens = self.read_passes(streams, probe, passes, resident_len)
        row = Row(
            run_name=self.model,
            batch_size=1,
            input_len=probe_len,
            output_len=1,
            prefill_latency=(probe.token_ms[0] - probe.sent_ms) / 1e3,
            phase=phase if latencies else "discarded",
            mixing=True,
            residents=residents,
            resident_len=resident_len,
            pass_latencies=[x / 1e3 for x in latencies],
            pass_kv_tokens=kv_tokens,
        )
        self.rows.append(row)
        log.info(
            "%s %d residents x %d with a %d-token probe: passes %s ms, first token "
            "%.1f ms",
            row.phase,
            residents,
            resident_len,
            probe_len,
            " ".join(f"{x:.1f}" for x in latencies) or "-",
            1e3 * row.prefill_latency,
        )
        return row

    def read_passes(
        self,
        streams: Sequence[Stream],
        probe: Stream,
        passes: int,
        resident_len: int,
    ) -> tuple[list[float], list[int]]:
        """The probe's pass latencies in milliseconds and the KV tokens their
        residents attended, read from the residents' tokens; empty when the passes
        cannot be read (run_mixed)."""
        first = probe.token_ms[0]
        started = max(s.token_ms[0] for s in streams)
        decode = [
            b - a
            for s in streams
            for a, b in zip(s.token_ms, s.token_ms[1:])
            if a >= started and b <= probe.sent_ms
        ]
        if not decode:
            return [], []
        long_ms = LONG_STEPS * statistics.median(decode) + LONG_SLACK_MS
        # An engine whose passes follow its slots or split prompts' last tokens off,
        # as llama.cpp's do, always mixes, and the probe's last passes can be
        # short, so any token may end its last pass.
        short = self.by_passes
        ends = []
        for s in streams:
            t = s.token_ms
            ending = [i for i in range(1, len(t)) if short or t[i] - t[i - 1] > long_ms]
            if not ending:
                return [], []
            # The resident's token for the probe's last pass: calibration reads the
            # streams one by one, so it can come a little before or after the
            # probe's first token, but within half the pass.
            i = min(ending, key=lambda i: abs(t[i] - first))
            if (
                abs(t[i] - first) > 0.5 * (t[i] - t[i - 1])
                or i <= passes
                or t[i - passes] < probe.sent_ms
            ):
                return [], []
            ends.append(i)
        # Pass k ends at token i - passes + 1 + k of a resident whose token i ends
        # the last, and finds it holding i - passes + 1 + k tokens.
        latencies = [
            statistics.median(
                s.token_ms[i - passes + 1 + k] - s.token_ms[i - passes + k]
                for s, i in zip(streams, ends)
            )
            for k in range(passes)
        ]
        if not short and min(latencies[1:]) <= long_ms:
            return [], []
        kv_tokens = [
            sum(resident_len + i - passes + k for i in ends) for k in range(passes)
        ]
        return latencies, kv_tokens

    # The fit --------------------------------------------------------------------

    def mixed_into(self, row: Row) -> bool:
        """Whether a batch's prefill ran mixed passes: the engine mixed, and its
        prompts took more than one pass, so those that finished first decoded in
        the passes after."""
        return bool(
            row.mixing
            and self.chunk
            and row.batch_size > 1
            and len(self.mixed_batch_passes_ms(self.engine_profile.step, row)) > 1
        )

    def plain(self, rows: Sequence[Row]) -> list[Row]:
        """The batches among rows that ran no mixed passes; every batch when the fit
        goes through the passes."""
        if self.by_passes:
            return [r for r in rows if not r.residents]
        return [r for r in rows if not r.residents and not self.mixed_into(r)]

    def fit_rows(self, rows: Sequence[Row]) -> StepModel:
        """The step model fitted to each case's median run: prefill and decode to
        the batches that ran no mixed passes, decode to the decode cases too, and
        the mixed decode cost to the mixed runs' passes; or, through the passes,
        decode to the decode steps and the rest to every batch's prefill as its
        passes run and to the probes' middle passes (fit_passes)."""
        prefill = case_medians(self.plain([r for r in rows if r.phase != "decode"]))
        # Where the step is measured by resident count, it comes from the runs
        # timed for it and the decode cases alone: a batch's own decode steps,
        # after short prompts or ones cached in part, run cheaper than those of
        # requests that arrive together.
        by_rows = self.engine.decode_by_rows and any(map(self.decode_rows_run, rows))
        decode = [
            r
            for r in [
                *([] if by_rows else prefill),
                *case_medians([r for r in rows if r.phase == "decode"]),
            ]
            if r.median_decode_latency is not None
        ]
        mixed = [r for r in rows if r.residents]
        if self.by_passes:
            return StepModel(
                **fit_passes(prefill, self.engine_profile, mixed),
                **fit_decode(decode, self.engine.decode_by_rows),
            )
        step = StepModel(
            **fit_prefill(prefill, self.chunk),
            **fit_decode(decode, self.engine.decode_by_rows),
        )
        if mixed:
            step = dataclasses.replace(
                step, **fit_mixed(mixed, step, self.engine_profile)
            )
        return step

    def fit(self) -> StepModel:
        rows = [r for r in self.rows if r.phase in ("fit", "decode")]
        cases = case_medians(self.plain([r for r in rows if r.phase == "fit"]))
        decode = [
            r
            for r in cases + case_medians([r for r in rows if r.phase == "decode"])
            if r.median_decode_latency is not None
        ]
        if len(cases) < 3 or len(decode) < 3:
            raise CalibrationError(
                f"too few measurements to fit: {len(cases)} prefill cases, "
                f"{len(decode)} decode"
            )
        mixed = {case_of(r) for r in rows if r.residents}
        if self.probes and len(mixed) < 3:
            discarded = sum(r.phase == "discarded" for r in self.rows)
            raise CalibrationError(
                f"too few mixed cases: {len(mixed)}, with {discarded} runs "
                "discarded (see the log)"
            )
        step = self.fit_rows(rows)
        for row in self.rows:
            self.predict(step, row)
        log.info("fitted step model: %s", asdict(step))
        return step

    def predicted_passes_ms(self, step: StepModel, row: Row) -> list[float]:
        """A mixed run's passes as the step model predicts them: the probe's piece,
        the residents' decoding at the KV they attended, and the piece's attention
        over that KV."""
        pieces = probe_pieces(self.engine_profile, row.residents, row.input_len)
        return [
            step.pieces_ms([(row.input_len, 0, done, count)])
            + step.mixed_decode_ms(row.residents, kv)
            + step.mixed_attention_ms(count, kv)
            for (done, count), kv in zip(pieces, row.pass_kv_tokens)
        ]

    def mixed_batch_passes_ms(self, step: StepModel, row: Row) -> list[float]:
        """A static batch's prefill passes on an engine that mixes, as the step model
        times them: each fills the chunk size, less a row per prompt that finished
        before it and still streams, with prompt pieces in order
        (Profile.pass_pieces), and costs its pieces plus those rows' mixed decode
        cost; a pass that fits no piece never ends."""
        prompts = row.prompts
        work = [step.computed_tokens(prompt, cached) for prompt, cached in prompts]
        done = [0] * len(prompts)
        decoding: list[tuple[int, int]] = []
        queue = list(range(len(prompts)))
        passes: list[float] = []
        while queue:
            counts = self.engine_profile.pass_pieces(
                [(work[j] - done[j], done[j], prompts[j][0] - work[j]) for j in queue],
                self.chunk - len(decoding),
            )
            if not counts:
                return [*passes, math.inf]
            took = step.pieces_ms(
                (*prompts[j], done[j], count) for j, count in zip(queue, counts)
            )
            if decoding:
                kv = sum(prompt - 1 + generated for prompt, generated in decoding)
                took += step.mixed_decode_ms(len(decoding), kv)
            passes.append(took)
            # A stream that has its output_len tokens leaves the passes after.
            decoding = [
                (prompt, generated + 1)
                for prompt, generated in decoding
                if generated + 1 < row.output_len
            ]
            for j, count in zip(queue, counts):
                done[j] += count
                if done[j] == work[j] and row.output_len > 1:
                    decoding.append((prompts[j][0], 1))
            queue = [j for j in queue if done[j] < work[j]]
        return passes

    def batch_prefill_ms(self, step: StepModel, row: Row) -> float:
        """A batch's time to its last first token as the step model predicts it:
        through its passes when the fit goes through them (Profile.block_terms), as
        the engine's mixed passes when it ran some, and as one prefill otherwise."""
        if self.by_passes:
            engine = dataclasses.replace(self.engine_profile, step=step)
            return step.duration_ms(engine.block_terms(row.prompts, row.output_len))
        if self.mixed_into(row):
            return sum(self.mixed_batch_passes_ms(step, row))
        return step.prefill_batch_ms(row.prompts, self.chunk)

    def ahead_ms(self, step: StepModel, row: Row) -> float:
        """The decode steps a mixed run's probe waits behind, sent as a resident
        token came: those the engine runs ahead of the host
        (Profile.steps_ahead), the residents a token short of the KV they attended
        in the probe's first pass for each step before it."""
        ahead = self.engine_profile.steps_ahead
        kv = row.pass_kv_tokens[0] if row.pass_kv_tokens else 0
        return sum(
            step.decode_step_ms(row.residents, max(0, kv - (ahead - s) * row.residents))
            for s in range(ahead)
        )

    def predict(self, step: StepModel, row: Row) -> None:
        if row.residents:
            passes = self.predicted_passes_ms(step, row)
            row.predicted_pass_latencies = [x / 1e3 for x in passes]
            row.predicted_prefill_latency = (
                self.ahead_ms(step, row) + sum(passes)
            ) / 1e3
            return
        row.predicted_prefill_latency = self.batch_prefill_ms(step, row) / 1e3
        if row.median_decode_latency is not None:
            row.predicted_decode_latency = (
                step.decode_step_ms(row.batch_size, row.kv_tokens) / 1e3
            )

    def decoding_passes(self, row: Row) -> int:
        """Through the passes, how many of a batch's passes decode its prompts that
        finished in an earlier one; zero otherwise."""
        if not self.by_passes:
            return 0
        counted = dataclasses.replace(self.engine_profile, step=MIXED_ZERO_STEP)
        terms = counted.block_terms(row.prompts, row.output_len)
        return terms["mixed_decode_overhead_ms"]

    def margins(self, step: StepModel) -> tuple[dict[str, float], dict[str, Any]]:
        """The residuals' high quantiles, each case predicted by a fit that never
        saw it, so the margins hold for shapes off the grid: prefill over the fit
        runs of batches that ran no mixed passes, decode over their every listed
        step and the decode cases', or every batch's when the fit goes through the
        passes, each predicted at its own KV, and, mixing, mixed over the probes'
        middle passes, under the full fit's prefill and decode, or through the
        passes, under a fit that left their case out. There a batch whose prompts
        decode beside each other, which the host never sends an engine that
        orders prompts by slot, sets no margin. Nor does a decode step the fit
        predicts past the TPOT, unless every step is: plans keep each response on
        pace, so the host runs such a step only on slack that faster ones left,
        and its error, which grows with its length, would be charged to every
        step the host plans; the provenance records those residuals apart."""
        rows = [r for r in self.rows if r.phase in ("fit", "decode")]
        timed = self.plain([r for r in rows if r.phase == "fit"])
        timed += [r for r in rows if r.phase == "decode"]
        probes = [r for r in rows if r.residents]
        tpot = self.engine_profile.slo.tpot_ms
        prefill: list[float] = []
        decode: list[float] = []
        past_tpot: list[float] = []
        mixed: list[float] = []
        for case in sorted({case_of(r) for r in timed}):
            held = [r for r in timed if case_of(r) == case]
            fitted = self.fit_rows([r for r in rows if case_of(r) != case])
            for r in held:
                if r.phase == "fit" and not self.decoding_passes(r):
                    predicted = self.batch_prefill_ms(fitted, r)
                    prefill.append(1e3 * r.prefill_latency - predicted)
                if r.median_decode_latency is not None:
                    for kv, latency in r.decode_steps():
                        predicted = fitted.decode_step_ms(r.batch_size, kv)
                        kept = decode if predicted <= tpot else past_tpot
                        kept.append(latency - predicted)
        for case in sorted({case_of(r) for r in probes}):
            held = [r for r in probes if case_of(r) == case]
            if self.by_passes:
                fitted = self.fit_rows([r for r in rows if case_of(r) != case])
            else:
                others = [r for r in probes if case_of(r) != case]
                fitted = dataclasses.replace(
                    step, **fit_mixed(others, step, self.engine_profile)
                )
            for r in held:
                predicted = self.predicted_passes_ms(fitted, r)
                mixed.extend(
                    1e3 * took - p
                    for took, p in middle(list(zip(r.pass_latencies, predicted)))
                )
        if not decode:
            decode, past_tpot = past_tpot, []
        margins = {
            "prefill": round(max(0.0, quantile(prefill, MARGIN_QUANTILE)), 3),
            "decode": round(max(0.0, quantile(decode, MARGIN_QUANTILE)), 3),
        }
        residuals = {"prefill_ms": summary(prefill), "decode_ms": summary(decode)}
        if past_tpot:
            residuals["decode_past_tpot_ms"] = summary(past_tpot)
        if mixed:
            margins["mixed"] = round(max(0.0, quantile(mixed, MARGIN_QUANTILE)), 3)
            residuals["mixed_pass_ms"] = summary(mixed)
        if probes:
            # Under the full fit: batches that ran mixed passes, and probes from
            # sending to their first token, behind the steps the engine runs ahead.
            residuals["mixed_batch_ms"] = summary(
                [
                    1e3 * (r.prefill_latency - r.predicted_prefill_latency)
                    for r in rows
                    if self.mixed_into(r)
                ]
            )
            residuals["probe_first_token_ms"] = summary(
                [
                    1e3 * (r.prefill_latency - r.predicted_prefill_latency)
                    for r in probes
                ]
            )
        log.info("margins: %s", margins)
        return margins, residuals

    async def validate(
        self, step: StepModel, margins: dict[str, float]
    ) -> dict[str, Any]:
        """Holdout cases off the grid, measured live and predicted: the fit must be
        right on average. With the mixed sweep, the mixed holdouts' middle passes
        are points too, and so is each probe's first token, against the decode
        steps the engine runs ahead and then its passes, from sending, with the
        margins a plan adds: the decode margin for each step ahead, the prefill
        margin once, and the mixed margin per pass. Each mixed holdout runs
        mixed_holdout_runs times, and the run with the median first token stands
        for it (median_mixed_run), since where the engine places a prompt's cells
        can change its passes severalfold between identical runs; the profile
        needs at least one such holdout to show the engine's mixed passes. Through
        the passes, a holdout batch's prefill gets the mixed margin besides for
        each pass its prompts decode in, and the deep mixed holdout's points
        (deep_mixed_holdout) are recorded apart, with their largest error and those
        left uncovered, outside the verdict. The points the prediction plus margin
        leaves uncovered are recorded rather than refused, since timing noise past
        the margin is expected."""
        # Each point: its kind, case, observed and predicted ms, and margin.
        points: list[tuple[str, str, float, float, float]] = []
        for batch_size, input_len in self.sweep.holdouts:
            if not self.admits(batch_size, input_len):
                self.skipped.append(f"holdout {batch_size} x {input_len}")
                continue
            row = await self.run_case(batch_size, input_len, 0, "holdout")
            self.predict(step, row)
            case = f"{batch_size} x {input_len}"
            mixed_ms = margins.get("mixed", 0.0) * self.decoding_passes(row)
            points.append(
                (
                    "prefill",
                    case,
                    1e3 * row.prefill_latency,
                    1e3 * row.predicted_prefill_latency,
                    margins["prefill"] + mixed_ms,
                )
            )
            if row.median_decode_latency is not None:
                points.append(
                    (
                        "decode",
                        case,
                        1e3 * row.median_decode_latency,
                        1e3 * row.predicted_decode_latency,
                        margins["decode"],
                    )
                )
        by_rows = self.engine.decode_by_rows
        for rows in self.sweep.decode_row_holdouts if by_rows else ():
            case = self.decode_rows_case(rows)
            if case is None:
                self.skipped.append(f"decode rows holdout {rows}")
                continue
            # The run with the median step stands for the count, the lower of two.
            runs = [
                await self.run_case(rows, case[0], 0, "holdout", case[1])
                for _ in range(self.sweep.mixed_holdout_runs)
            ]
            runs.sort(key=lambda r: r.median_decode_latency)
            row = runs[(len(runs) - 1) // 2]
            self.predict(step, row)
            points.append(
                (
                    "decode",
                    f"{rows} x {case[0]}",
                    1e3 * row.median_decode_latency,
                    1e3 * row.predicted_decode_latency,
                    margins["decode"],
                )
            )
        for count, resident_len in self.sweep.mixed_holdouts if self.probes else ():
            residents = self.resident_count(count)
            if not self.admits_mixed(residents, resident_len):
                self.skipped.append(f"mixed holdout {residents} x {resident_len}")
                continue
            row = await self.median_mixed_run(step, residents, resident_len)
            if row is not None:
                points.extend(self.mixed_points(row, margins))
        deep_points: list[tuple[str, str, float, float, float]] = []
        if self.probes and self.by_passes:
            deep = self.deep_mixed_holdout()
            if deep is None:
                self.skipped.append("deep mixed holdout")
            else:
                row = await self.run_mixed(*deep, "holdout")
                if row.phase != "discarded":
                    self.predict(step, row)
                    deep_points = self.mixed_points(row, margins)
        if self.probes and not any(kind == "mixed" for kind, *_ in points):
            # The fit can come from rows timed elsewhere; only the holdouts show
            # this engine running mixed passes.
            return {
                "passed": False,
                "points": len(points),
                "reason": "no mixed holdout showed the engine's mixed passes",
            }
        if not points:
            return {
                "passed": False,
                "points": 0,
                "reason": "no holdout fits the engine",
            }
        errors, uncovered = judge(points)
        median = statistics.median(errors)
        coverage = 1 - len(uncovered) / len(points)
        result: dict[str, Any] = {
            "passed": median <= VALIDATION_MEDIAN_ERROR,
            "points": len(points),
            "median_error": round(median, 4),
            "max_error": round(max(errors), 4),
            "coverage": round(coverage, 3),
            "uncovered": uncovered,
        }
        decode = [p for p in points if p[0] == "decode"]
        if by_rows and decode:
            # How far the decode holdouts lie from the step read off the points.
            decode_errors, _ = judge(decode)
            result["decode"] = {
                "points": len(decode),
                "median_error": round(statistics.median(decode_errors), 4),
                "max_error": round(max(decode_errors), 4),
                "target": DECODE_ROWS_ERROR,
                "over_target": [
                    f"{case}: {observed_ms:.1f} ms against {predicted_ms:.1f}"
                    for (_, case, observed_ms, predicted_ms, _), error in zip(
                        decode, decode_errors
                    )
                    if error > DECODE_ROWS_ERROR
                ],
            }
        if deep_points:
            deep_errors, deep_uncovered = judge(deep_points)
            result["deep"] = {
                "case": deep_points[0][1],
                "max_error": round(max(deep_errors), 4),
                "uncovered": deep_uncovered,
            }
        log.info("validation: %s", result)
        return result

    async def median_mixed_run(
        self, step: StepModel, residents: int, resident_len: int
    ) -> Row | None:
        """A mixed holdout's runs, mixed_holdout_runs of them, each predicted, and
        the one with the median first token among those that showed their passes,
        the lower of two; None when none did."""
        rows = []
        for _ in range(self.sweep.mixed_holdout_runs):
            row = await self.run_mixed(residents, resident_len, "holdout")
            if row.phase != "discarded":
                self.predict(step, row)
                rows.append(row)
        if not rows:
            return None
        rows.sort(key=lambda r: r.prefill_latency)
        return rows[(len(rows) - 1) // 2]

    def mixed_points(
        self, row: Row, margins: dict[str, float]
    ) -> list[tuple[str, str, float, float, float]]:
        """A predicted mixed run's validation points: its probe's middle passes,
        each with the mixed margin, and its first token, with the margins a plan
        adds before it."""
        case = f"{row.residents} residents x {row.resident_len}"
        observed = [1e3 * x for x in row.pass_latencies]
        predicted = [1e3 * x for x in row.predicted_pass_latencies]
        points = [
            ("mixed", case, took, p, margins["mixed"])
            for took, p in middle(list(zip(observed, predicted)))
        ]
        points.append(
            (
                "first token",
                case,
                1e3 * row.prefill_latency,
                1e3 * row.predicted_prefill_latency,
                margins["prefill"]
                + margins["mixed"] * len(predicted)
                + margins["decode"] * self.engine_profile.steps_ahead,
            )
        )
        return points

    def assemble(
        self,
        seed: Profile | None,
        limits: Profile,
        step: StepModel,
        margins: dict[str, float],
        residuals: dict[str, Any],
        validation: dict[str, Any],
        described: dict[str, Any],
    ) -> Profile:
        counts: dict[str, int] = {}
        for row in self.rows:
            counts[row.phase] = counts.get(row.phase, 0) + 1
        provenance = {
            "fitted": True,
            "fitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": {"kind": self.engine.name, **described},
            "model": self.model,
            "attention": self.layout,
            "timing": "router clock: send to the last first token, then the passes "
            "while every stream decodes; with the mixed sweep, the residents' "
            "intervals while a probe prefills",
            "mixing": self.mixing,
            "page_size": limits.page_size,
            "sweep": asdict(self.sweep),
            "rows_file": str(self.rows_file) if self.rows_file else None,
            "elapsed_s": round(self.elapsed_s(), 1),
            "measurements": counts,
            "skipped": self.skipped,
            "residuals": residuals,
            "validation": validation,
            "seed": seed.provenance if seed else None,
        }
        profile = Profile(
            name=self.model,
            workload=self.workload,
            step=step,
            slo=seed.slo if seed else NEW_SLO,
            provider=seed.provider if seed else NO_PROVIDER,
            kv_capacity_tokens=limits.kv_capacity_tokens,
            context_tokens=limits.context_tokens,
            # The seed's, which the operator may have set to what the provider
            # serves, or else the model's own.
            model_context_tokens=(seed.model_context_tokens if seed else None)
            or self.layout.get("max_position_embeddings"),
            max_running_requests=limits.max_running_requests,
            chunk_size_tokens=limits.chunk_size_tokens,
            mixed_batches=limits.mixed_batches,
            min_chunk_tokens=limits.min_chunk_tokens,
            page_size=limits.page_size,
            slot_order=limits.slot_order,
            tail_tokens=limits.tail_tokens,
            steps_ahead=limits.steps_ahead,
            margins_ms=margins,
            provenance=provenance,
        )
        # A piece halfway into the longest prompt the sweep ran.
        longest = max(
            (n for n in self.sweep.input_lens if self.admits(1, n)),
            default=self.context,
        )
        guide = pass_sizes(profile, longest)
        return dataclasses.replace(
            profile, provenance={**provenance, "pass_size": guide}
        )


async def calibrate(
    engine: Engine,
    model: str,
    vocab_size: int,
    workload: str,
    *,
    seed: Profile | None,
    out: Path,
    rows_file: Path | None = None,
    layout: dict[str, Any] | None = None,
    sweep: Sweep | None = None,
) -> Profile:
    """Fit the profile against the engine, from the sweep or from rows_file, write
    every row beside the profile file, and write the profile only if validation
    passed. A seed profile for another workload is refused before the engine is
    touched or any file written, since its SLO is that workload's and its engine was
    launched for it."""
    try:
        if seed is not None and seed.workload != workload:
            raise CalibrationError(
                f"{out} holds a {seed.workload} profile; calibrate {workload} into a "
                f"profile file of its own, against the engine launched for {workload}"
            )
        calibrator = Calibrator(
            engine,
            model,
            vocab_size,
            workload,
            sweep=sweep,
            layout=layout,
            rows_file=rows_file,
        )
        try:
            profile = await calibrator.run(seed)
        finally:
            write_rows(measurements_path(out), calibrator.rows)
    finally:
        await engine.upstream.aclose()
    validation = profile.provenance["validation"]
    if not validation["passed"]:
        if seed is not None and seed.provenance.get("fitted"):
            log.error("validation failed; %s keeps the previous profile", out)
        raise CalibrationError(f"validation failed: {validation}")
    profile.write(out)
    log.info("profile written to %s", out)
    return profile
