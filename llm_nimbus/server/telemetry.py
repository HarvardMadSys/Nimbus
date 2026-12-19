"""One record per request, appended to a JSONL file: what was decided and why, when
each of its tokens arrived from the engine, how many it produced, and whether it
met the SLOs, as the library scores them, a declined request's record ending at
its decline; and the latency readings a set of records gives."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import orjson

from llm_nimbus.scoring import tokens_produced

# The percentiles each latency reading reports.
PERCENTILES = (50, 90, 99)


@dataclass(slots=True)
class Record:
    request_id: str
    session_id: str | None
    policy: str
    route: str | None
    decision: str
    arrival_ms: float
    dispatch_ms: float
    # When the request was written to the engine.
    sent_ms: float
    first_token_ms: float
    completion_ms: float
    prompt_tokens: int
    cached_tokens_estimated: int
    cached_tokens_reported: int | None
    output_tokens: int
    ttft_deadline_ms: float
    cutoff_ms: float
    ttft_miss: bool
    tpot_miss: bool
    tpot_overrun_ms: float
    # The caller's own id for the request, if it gave one.
    caller_request_id: str | None = None
    # What the caller said with the request: how long it had held the request,
    # which arrival_ms already counts, and its remote first-token latency, which
    # cutoff_ms counts from, as it gave it or, where it gave the latency's line,
    # the line at the prompt's exact tokens; None for one it did not give.
    elapsed_ms: float | None = None
    remote_ttft_ms: float | None = None
    # When the response's tokens arrived: one time per token from the engine,
    # whose running count splits a chunk it merged.
    token_ms: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LatencyReadings:
    """The 50th, 90th, and 99th percentiles of TTFT, from arrival to the first
    token, in seconds, and of TPOT, a response's mean interval after its first
    token, in milliseconds, over the responses of two or more tokens, pooling
    every request the engine served. Percentiles interpolate linearly between the
    closest ranks, and a reading without a sample is None."""

    ttft_p50_s: float | None
    ttft_p90_s: float | None
    ttft_p99_s: float | None
    tpot_p50_ms: float | None
    tpot_p90_ms: float | None
    tpot_p99_ms: float | None

    @classmethod
    def from_samples(
        cls, ttft_s: Iterable[float], tpot_ms: Iterable[float]
    ) -> LatencyReadings:
        ttft, tpot = sorted(ttft_s), sorted(tpot_ms)
        return cls(
            *(_percentile(ttft, q) for q in PERCENTILES),
            *(_percentile(tpot, q) for q in PERCENTILES),
        )

    def cells(self) -> tuple[str, str]:
        """P50 / P90 / P99 of TTFT, in seconds to two places, and of TPOT, in whole
        milliseconds; "-" for a reading without a sample."""

        def cell(values: tuple[float | None, ...], digits: int) -> str:
            if any(value is None for value in values):
                return "-"
            return " / ".join(f"{value:.{digits}f}" for value in values)

        return (
            cell((self.ttft_p50_s, self.ttft_p90_s, self.ttft_p99_s), 2),
            cell((self.tpot_p50_ms, self.tpot_p90_ms, self.tpot_p99_ms), 0),
        )

    def __str__(self) -> str:
        ttft, tpot = self.cells()
        return f"TTFT P50 / P90 / P99 {ttft} s; TPOT P50 / P90 / P99 {tpot} ms"


def ttft_s(record: Mapping[str, Any]) -> float | None:
    """A record's TTFT, from arrival to the first token, in seconds; None for a
    request that never had one."""
    first = record.get("first_token_ms")
    if first is None or not record.get("token_ms"):
        return None
    return (first - record["arrival_ms"]) / 1_000


def tpot_ms(record: Mapping[str, Any]) -> float | None:
    """A record's TPOT, its mean interval after the first token, the last token
    less the first over the tokens less one, in milliseconds; None under two."""
    times = record.get("token_ms") or []
    tokens = tokens_produced(times, record.get("output_tokens") or 0)
    if not times or tokens < 2:
        return None
    return (times[-1] - times[0]) / (tokens - 1)


def latency_readings(records: Iterable[Mapping[str, Any]]) -> LatencyReadings:
    """The latency readings of records as the JSONL holds them."""
    ttft, tpot = [], []
    for record in records:
        if (value := ttft_s(record)) is not None:
            ttft.append(value)
        if (value := tpot_ms(record)) is not None:
            tpot.append(value)
    return LatencyReadings.from_samples(ttft, tpot)


def _percentile(ordered: Sequence[float], q: float) -> float | None:
    """The q-th percentile of sorted values; None without values."""
    if not ordered:
        return None
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class Telemetry:
    """Append-only JSONL writer, writing nothing without a path; keep also holds
    every record in memory, for tests."""

    def __init__(self, path: Path | None, keep: bool = False) -> None:
        self.path = path
        self.keep = keep
        self.records: list[Record] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("ab")
        else:
            self._file = None

    def write(self, record: Record) -> None:
        if self.keep:
            self.records.append(record)
        if self._file is not None:
            data = asdict(record)
            for key, value in data.items():
                if isinstance(value, float) and math.isinf(value):
                    data[key] = None
            self._file.write(orjson.dumps(data) + b"\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
