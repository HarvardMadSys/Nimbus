"""Calibration against fake engines, SGLang's and llama-server's, that run a hidden
step model on a virtual clock: the sweep must recover the model exactly and
validate, mixed decode cost included on an engine that mixes, with or without KV
pages, discarding passes that are not those the chunk size implies and refusing a
profile when no holdout shows them, and on llama-server through every batch's passes
in slot order, with or without split tails, its probes counted back from their
first tokens; decode runs at the KV pool's share; on an engine that mixes, decode
runs and residents that plant their prompts, so no stream decodes while a long
prompt prefills beside it; each mixed holdout judged by its median run, and a deep
mixed holdout far past every mixed case recorded outside the verdict; the pass-size
guide; rows from a file must fit the same way, and rows that mispredict
the engine must fail validation; decode steps priced past the TPOT stay out of the
decode margin; a profile file for another workload is refused untouched."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from unittest import mock

import httpx
import numpy as np

from llm_nimbus.calibrate import (
    NEW_SLO,
    NO_PROVIDER,
    PLANT_TAIL_TOKENS,
    CalibrationError,
    Calibrator,
    Row,
    Sweep,
    calibrate,
    fit_nonnegative,
    measurements_path,
    pass_sizes,
)
from llm_nimbus.profile import Profile, StepModel
from llm_nimbus.server.engines import LlamaCpp, Sglang
from llm_nimbus.server.tests.fixtures import PROFILE
from llm_nimbus.server.tests.llama_server import N_BATCH, FakeLlamaServer, FakeTask
from llm_nimbus.server.upstream import Upstream

HIDDEN = StepModel(
    prefill_batch_overhead_ms=20.0,
    prefill_token_work_ms=0.05,
    prefill_attention_work_ms=5e-5,
    decode_step_overhead_ms=15.0,
    decode_token_work_ms=1.0,
    decode_kv_attention_work_ms=2e-3,
    prefill_chunk_overhead_ms=5.0,
    prefill_cached_token_ms=2e-3,
)
# The mixing engine's: decode steps short beside a chunk's prefill, as on GPUs, and
# what decoding residents adds to a pass that also prefills.
HIDDEN_MIXED = replace(
    HIDDEN,
    decode_step_overhead_ms=3.0,
    mixed_decode_overhead_ms=4.0,
    mixed_decode_token_work_ms=0.5,
    mixed_decode_kv_attention_work_ms=1e-3,
)
# llama-server's: decoding beside prompt pieces adds less than a decode step, and
# the prompt tokens attend over the KV of the requests decoding beside them.
LLAMA_HIDDEN = replace(
    HIDDEN,
    mixed_decode_overhead_ms=0.5,
    mixed_decode_token_work_ms=0.2,
    mixed_decode_kv_attention_work_ms=5e-4,
    mixed_attention_work_ms=3e-5,
)
CHUNK = 256
SMALL_SWEEP = Sweep(
    batch_sizes=(1, 3, 8),
    input_lens=(64, 256, 1_024),
    cached_shares=(0.0, 0.5),
    output_len=16,
    repeats=2,
    holdouts=((1, 512), (2, 128), (4, 192), (6, 64)),
    residents=(1, 2, 4),
    resident_lens=(32, 128),
    probe_chunks=3,
    mixed_holdouts=((3, 64),),
)
# Enough batches whose prompts finish in different passes, as llama-server runs
# them, to tell what decoding beside a prompt adds from the prompt's attention.
LLAMA_SWEEP = replace(
    SMALL_SWEEP, batch_sizes=(1, 2, 3, 8), input_lens=(64, 160, 256, 1_024)
)
# Prompts drawn from this many ids never share a prefix by chance.
VOCAB = 1 << 40


def common_prefix(a: list[int], b: tuple[int, ...]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@dataclass
class FakeRequest:
    ids: list[int]
    max_tokens: int
    cached: int
    merge: int = 1
    generated: int = 0
    prefilled: int = 0
    events: asyncio.Queue = field(default_factory=asyncio.Queue)

    @property
    def done(self) -> bool:
        return self.generated >= self.max_tokens

    def emit(self) -> None:
        """One token: a chunk with the running output count, except that past the
        first token a merging engine sends one chunk per merge tokens."""
        self.generated += 1
        if self.generated > 1 and self.generated % self.merge and not self.done:
            return
        finish = "length" if self.done else None
        usage = {
            "prompt_tokens": len(self.ids),
            "completion_tokens": self.generated,
            "prompt_tokens_details": {"cached_tokens": self.cached},
        }
        self.events.put_nowait(
            {
                "choices": [{"index": 0, "text": "", "finish_reason": finish}],
                "usage": usage,
            }
        )
        if self.done:
            self.events.put_nowait({"choices": [], "usage": usage})
            self.events.put_nowait(None)


class TokenStream(httpx.AsyncByteStream):
    def __init__(self, request: FakeRequest) -> None:
        self.request = request

    async def __aiter__(self):
        while True:
            event = await self.request.events.get()
            if event is None:
                yield b"data: [DONE]\n\n"
                return
            yield b"data: " + json.dumps(event).encode() + b"\n\n"


class FakeEngine:
    """An engine on a virtual clock that runs the hidden step model exactly: prefill
    first, the whole queue as one batch, then decode steps; or, mixing, passes that
    decode every resident and fill the chunk size less a row per resident with
    queued prompt pieces in order, in whole KV pages as SGLang takes them. It may
    report mixing it does not do. A step advances the clock, emits one chunk per
    member with its text withheld, and lets every stream read its chunk before the
    next step, one ahead of whatever is sent in answer, as SGLang runs without its
    overlap scheduler. A prefix store reports cached tokens in whole pages."""

    def __init__(
        self,
        step: StepModel,
        *,
        pool: int = 20_000,
        cap: int = 8,
        merge: int = 1,
        mixed: bool = False,
        reports_mixing: bool | None = None,
        page_size: int = 1,
    ) -> None:
        self.step, self.pool, self.cap, self.merge = step, pool, cap, merge
        self.mixed, self.page_size = mixed, page_size
        self.reports_mixing = mixed if reports_mixing is None else reports_mixing
        self.now_s = 0.0
        self.queue: list[FakeRequest] = []
        self.residents: list[FakeRequest] = []
        self.streams: list[FakeRequest] = []
        self.prompts: list[tuple[int, ...]] = []
        self.wake = asyncio.Event()
        self.task: asyncio.Task | None = None
        # The steps run, and the requests sent while residents decoded, each with
        # the step count the engine sees it at: once the next step has run.
        self.steps = 0
        self.incoming: list[tuple[int, FakeRequest]] = []
        # Times the prefix store was emptied, and the prompts served.
        self.flushes = 0
        self.served = 0

    def clock(self) -> float:
        return self.now_s

    def info(self) -> dict:
        return {
            "version": "fake",
            "stream_interval": 1,
            "max_total_num_tokens": self.pool,
            "max_running_requests": self.cap,
            "max_req_input_len": 4_096,
            "chunked_prefill_size": CHUNK,
            "enable_mixed_chunk": self.reports_mixing,
            "page_size": self.page_size,
            "disable_overlap_schedule": True,
        }

    def upstream(self) -> Upstream:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/server_info":
                return httpx.Response(200, json=self.info())
            if request.url.path == "/v1/loads":
                return httpx.Response(
                    200, json={"accelerator": "fake GPU", "loads": []}
                )
            if request.url.path == "/flush_cache":
                if self.queue or self.residents or self.incoming:
                    return httpx.Response(400)
                self.prompts.clear()
                self.flushes += 1
                return httpx.Response(200)
            body = json.loads(request.content)
            stream = TokenStream(self.submit(body["prompt"], body["max_tokens"]))
            return httpx.Response(
                200, stream=stream, headers={"content-type": "text/event-stream"}
            )

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        return Upstream("http://engine", http=http, clock=self.clock)

    def submit(self, ids: list[int], max_tokens: int) -> FakeRequest:
        cached = max((common_prefix(ids, p) for p in self.prompts), default=0)
        self.prompts.append(tuple(ids))
        self.served += 1
        cached = min(cached, len(ids) - 1) // self.page_size * self.page_size
        request = FakeRequest(ids, max_tokens, cached, self.merge)
        if self.residents:
            self.incoming.append((self.steps + 1, request))
        else:
            self.queue.append(request)
        self.streams.append(request)
        self.wake.set()
        if self.task is None:
            self.task = asyncio.get_running_loop().create_task(self.run())
        return request

    def mixed_pass(self) -> None:
        """One pass: every piece takes its whole pages of the room; a prompt not yet
        started fits only if its whole pages do, and otherwise starts with the whole
        pages that fit, ending on a page boundary; a started one takes the room
        left."""
        page, room = self.page_size, CHUNK - len(self.residents)
        pieces = []
        for request in self.queue:
            work = self.step.computed_tokens(len(request.ids), request.cached)
            left = work - request.prefilled
            pages = -(-left // page) * page
            if (left if request.prefilled else pages) <= room:
                pieces.append((request, left))
                room -= pages
                continue
            take = room
            if not request.prefilled:
                aligned = (request.cached + room // page * page) // page * page
                take = aligned - request.cached
            if take > 0:
                pieces.append((request, take))
            break
        duration_ms = self.step.pieces_ms(
            (len(r.ids), r.cached, r.prefilled, take) for r, take in pieces
        )
        if self.residents:
            kv = sum(len(r.ids) - 1 + r.generated for r in self.residents)
            duration_ms += self.step.mixed_decode_ms(len(self.residents), kv)
        self.now_s += duration_ms / 1e3
        for request in self.residents:
            request.emit()
        finished = []
        for request, take in pieces:
            request.prefilled += take
            if request.prefilled == self.step.computed_tokens(
                len(request.ids), request.cached
            ):
                request.emit()
                finished.append(request)
        self.queue = [r for r in self.queue if all(r is not f for f in finished)]
        self.residents = [r for r in self.residents + finished if not r.done]

    async def run(self) -> None:
        while True:
            idle = not self.residents and not self.queue
            self.queue.extend(r for at, r in self.incoming if idle or at <= self.steps)
            self.incoming = [
                (at, r) for at, r in self.incoming if not idle and at > self.steps
            ]
            if self.queue and self.mixed:
                self.mixed_pass()
            elif self.queue:
                batch, self.queue = self.queue, []
                prompts = [(len(r.ids), r.cached) for r in batch]
                self.now_s += self.step.prefill_batch_ms(prompts, CHUNK) / 1e3
                for request in batch:
                    request.emit()
                self.residents.extend(r for r in batch if not r.done)
            elif self.residents:
                kv = sum(len(r.ids) - 1 + r.generated for r in self.residents)
                self.now_s += self.step.decode_step_ms(len(self.residents), kv) / 1e3
                for request in self.residents:
                    request.emit()
                self.residents = [r for r in self.residents if not r.done]
            else:
                self.wake.clear()
                await self.wake.wait()
                continue
            self.steps += 1
            for _ in range(1_000):
                if all(r.events.empty() for r in self.streams):
                    break
                await asyncio.sleep(0)
            self.streams = [r for r in self.streams if not r.done]


def benchmark_rows(step: StepModel) -> list[dict]:
    """Rows as SGLang's one_batch benchmark writes them, timed by the given model."""
    return [
        benchmark_row(step, batch_size, input_len)
        for batch_size in (1, 2, 4)
        for input_len in (128, 512, 1_024)
    ]


def benchmark_row(
    step: StepModel, batch_size: int, input_len: int, decode_scale: float = 1.0
) -> dict:
    """One case's row as the one_batch benchmark writes it, timed by the given
    model, its decode steps decode_scale times as long."""
    prefill = step.prefill_batch_ms([(input_len, 0)] * batch_size, CHUNK) / 1e3
    kv = batch_size * (input_len - 1 + 8)
    decode = decode_scale * step.decode_step_ms(batch_size, kv) / 1e3
    return {
        "run_name": "default",
        "batch_size": batch_size,
        "input_len": input_len,
        "output_len": 16,
        "prefill_latency": prefill,
        "prefill_throughput": batch_size * input_len / prefill,
        "median_decode_latency": decode,
        "median_decode_throughput": batch_size / decode,
    }


def calibrate_into(
    directory: str, engine: FakeEngine, rows: list[dict] | None = None
) -> Profile:
    """Run calibrate() against the engine, from the sweep or from these rows."""
    rows_file = None
    if rows is not None:
        rows_file = Path(directory) / "one_batch.jsonl"
        rows_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return asyncio.run(
        calibrate(
            Sglang(engine.upstream()),
            "fake-model",
            VOCAB,
            "chat",
            seed=None,
            out=Path(directory) / "profile.json",
            rows_file=rows_file,
            layout={"layout": "full"},
            sweep=SMALL_SWEEP,
        )
    )


def measured(directory: str) -> list[dict]:
    """The rows calibration wrote beside the profile in directory."""
    path = measurements_path(Path(directory) / "profile.json")
    return [json.loads(line) for line in path.read_text().splitlines()]


def coefficients(step: StepModel) -> list[float]:
    """The step model's coefficients, those it was not calibrated for left out, and
    the decode step's points by resident count, which are no coefficients."""
    return [
        value
        for name, value in asdict(step).items()
        if value is not None and name != "decode_rows_ms"
    ]


class Fitting(unittest.TestCase):
    def test_nonnegative_fit_recovers_exact_coefficients_and_clips_negative_ones(
        self,
    ) -> None:
        rng = np.random.default_rng(0)
        design = np.column_stack(
            [np.ones(30), rng.uniform(1, 100, 30), rng.uniform(1e3, 1e6, 30)]
        )
        exact = fit_nonnegative(design, design @ np.array([3.0, 0.5, 1e-4]))
        np.testing.assert_allclose(exact, [3.0, 0.5, 1e-4], rtol=1e-6)
        clipped = fit_nonnegative(design, design @ np.array([3.0, -0.5, 1e-4]))
        self.assertEqual(clipped[1], 0.0)
        self.assertTrue(np.all(clipped >= 0))
        with_zero_column = fit_nonnegative(
            np.column_stack([design, np.zeros(30)]), design @ np.array([3.0, 0.5, 1e-4])
        )
        self.assertEqual(with_zero_column[3], 0.0)


class TheSweep(unittest.TestCase):
    def test_recovers_the_hidden_step_model_exactly_and_validates(self) -> None:
        engine = FakeEngine(HIDDEN)

        async def go() -> tuple[Profile, Calibrator]:
            local = engine.upstream()
            calibrator = Calibrator(
                Sglang(local),
                "fake-model",
                VOCAB,
                "chat",
                sweep=SMALL_SWEEP,
                layout={"layout": "full"},
            )
            try:
                return await calibrator.run(None), calibrator
            finally:
                await local.aclose()

        profile, calibrator = asyncio.run(go())
        np.testing.assert_allclose(
            coefficients(profile.step), coefficients(HIDDEN), rtol=1e-6, atol=1e-12
        )
        self.assertEqual(profile.margins_ms, {"prefill": 0.0, "decode": 0.0})
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        self.assertEqual(validation["points"], 2 * len(SMALL_SWEEP.holdouts))
        self.assertEqual(
            (
                profile.kv_capacity_tokens,
                profile.context_tokens,
                profile.max_running_requests,
                profile.chunk_size_tokens,
            ),
            (20_000, 4_096, 8, CHUNK),
        )
        # Batches whose prompts total more than the longest prompt are skipped.
        self.assertEqual(
            profile.provenance["skipped"], ["3 x 1024", "8 x 256", "8 x 1024"]
        )
        self.assertEqual(
            {r.phase for r in calibrator.rows}, {"warmup", "fit", "decode", "holdout"}
        )
        # Each batch size also runs once with prompts that fill the context or the
        # pool's 17,000-token share, timed for its decode steps alone.
        self.assertEqual(
            sorted(
                (r.batch_size, r.input_len)
                for r in calibrator.rows
                if r.phase == "decode"
            ),
            [(1, 4_080), (3, 4_080), (8, 2_109)],
        )
        self.assertEqual(
            {(r.input_len, r.cached_len) for r in calibrator.rows if r.cached_len},
            {(64, 32), (256, 128), (1_024, 512)},
        )
        self.assertEqual(profile.provenance["engine"]["version"], "fake")
        self.assertEqual(profile.provenance["engine"]["accelerator"], "fake GPU")
        # A new profile gets the TPOT, and no TTFT budget until the operator sets
        # one with the provider.
        self.assertEqual(profile.slo, NEW_SLO)
        self.assertEqual(profile.slo.ttft_budget_ms(10_000), 0.0)

    def test_calibrate_writes_rows_in_one_batch_format_and_the_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, FakeEngine(HIDDEN))
            out = Path(directory) / "profile.json"
            self.assertEqual(Profile.read(out).step, profile.step)
            rows = measured(directory)
        self.assertEqual(len(rows), sum(profile.provenance["measurements"].values()))
        first = rows[0]
        self.assertEqual(
            (first["batch_size"], first["input_len"], first["output_len"]), (1, 64, 16)
        )
        # Latencies are in seconds, as the one_batch benchmark writes them.
        self.assertAlmostEqual(
            first["prefill_latency"], HIDDEN.prefill_batch_ms([(64, 0)], CHUNK) / 1e3
        )
        self.assertAlmostEqual(
            first["median_decode_latency"], HIDDEN.decode_step_ms(1, 64 - 1 + 8) / 1e3
        )

    def test_a_profile_file_for_another_workload_is_refused_untouched(self) -> None:
        """Calibrating coding over a chat profile would keep chat's SLO, so it is
        refused before the engine sees a request or any file changes."""
        paths: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            return httpx.Response(500)

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "profile.json"
            PROFILE.write(out)
            measurements_path(out).write_text("{}\n")
            before = (out.read_text(), measurements_path(out).read_text())
            with self.assertRaisesRegex(CalibrationError, "holds a chat profile"):
                asyncio.run(
                    calibrate(
                        Sglang(Upstream("http://engine", http=http)),
                        "fake-model",
                        VOCAB,
                        "coding",
                        seed=Profile.read(out),
                        out=out,
                    )
                )
            after = (out.read_text(), measurements_path(out).read_text())
        self.assertEqual(after, before)
        self.assertEqual(paths, [])

    def test_the_model_s_context_comes_from_its_configuration_or_the_seed(
        self,
    ) -> None:
        """The model's context bounds a request on either route: a new profile takes
        it from the model's configuration, and an existing one keeps its own,
        which the operator may have set to what the provider serves."""
        layout = {"layout": "full", "max_position_embeddings": 131_072}

        async def go(seed: Profile | None) -> Profile:
            engine = FakeEngine(HIDDEN)
            calibrator = Calibrator(
                Sglang(engine.upstream()),
                "fake-model",
                VOCAB,
                "chat",
                sweep=SMALL_SWEEP,
                layout=layout,
            )
            return await calibrator.run(seed)

        fresh = asyncio.run(go(None))
        self.assertEqual(fresh.model_context_tokens, 131_072)
        self.assertEqual(fresh.context_tokens, 4_096)
        kept = asyncio.run(go(replace(fresh, model_context_tokens=65_536)))
        self.assertEqual(kept.model_context_tokens, 65_536)


class AMixingEngine(unittest.TestCase):
    def test_recovers_the_mixed_decode_cost_and_validates(self) -> None:
        engine = FakeEngine(HIDDEN_MIXED, mixed=True)
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, engine)
            rows = measured(directory)
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(HIDDEN_MIXED),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertEqual(
            profile.margins_ms, {"prefill": 0.0, "decode": 0.0, "mixed": 0.0}
        )
        self.assertTrue(profile.mixed_batches)
        self.assertTrue(profile.provenance["mixing"])
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        # A probe's first token waits for the decode step in flight when it was
        # sent, the step the engine runs ahead, and is predicted exactly too.
        self.assertEqual(profile.steps_ahead, 1)
        self.assertEqual(validation["uncovered"], [], validation)
        probes = [r for r in rows if r["residents"]]
        # Its fit times no pass through the prompts' attention over the residents'
        # KV, so no deep mixed holdout checks it.
        self.assertEqual(
            {(r["residents"], r["resident_len"]) for r in probes},
            {(1, 32), (2, 32), (4, 32), (1, 128), (2, 128), (4, 128), (3, 64)},
        )
        self.assertNotIn("deep", validation)
        self.assertNotIn("discarded", {r["phase"] for r in rows})
        # Each probe fills three passes of the chunk size less a row per resident,
        # and every pass and batch that ran mixed passes is predicted.
        for row in probes:
            self.assertEqual(row["input_len"], 3 * (CHUNK - row["residents"]))
            self.assertEqual(len(row["pass_latencies"]), 3)
            np.testing.assert_allclose(
                row["pass_latencies"], row["predicted_pass_latencies"], rtol=1e-9
            )
        mixed = [r for r in rows if r["batch_size"] * r["input_len"] > 2 * CHUNK]
        self.assertTrue(mixed)
        for row in mixed:
            if row["batch_size"] > 1 and not row["cached_len"]:
                self.assertAlmostEqual(
                    row["prefill_latency"], row["predicted_prefill_latency"]
                )

    def test_a_paged_engine_recovers_the_same_model(self) -> None:
        """With 16-token pages, a probe starts with the whole pages that fit beside
        its residents and fills the full room after, and every prediction takes
        the engine's pieces, so the fit is as exact as without pages."""
        engine = FakeEngine(HIDDEN_MIXED, mixed=True, page_size=16)
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, engine)
            rows = measured(directory)
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(HIDDEN_MIXED),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertEqual(profile.page_size, 16)
        self.assertTrue(profile.provenance["validation"]["passed"])
        for row in (r for r in rows if r["residents"]):
            room = CHUNK - row["residents"]
            self.assertEqual(row["input_len"], room // 16 * 16 + 2 * room)

    def test_rows_that_mixed_elsewhere_need_mixed_holdouts_here(self) -> None:
        """Rows from an engine that mixes fit, but this engine pauses its residents
        while reporting mixing, so no mixed holdout shows its passes, and the
        profile is refused rather than promising them."""
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            calibrate_into(first, FakeEngine(HIDDEN_MIXED, mixed=True))
            rows = [r for r in measured(first) if r["phase"] in ("warmup", "fit")]
            self.assertTrue(any(row["residents"] for row in rows))
            pausing = FakeEngine(HIDDEN_MIXED, reports_mixing=True)
            with self.assertRaises(CalibrationError) as caught:
                calibrate_into(second, pausing, rows)
            self.assertFalse((Path(second) / "profile.json").exists())
        self.assertIn("no mixed holdout", str(caught.exception))

    def test_an_engine_that_pauses_its_residents_is_not_fit_as_mixing(self) -> None:
        """An engine that reports mixing but prefills first pauses the residents
        for the probe's whole prefill, so no probe shows its passes and nothing is
        fit."""
        engine = FakeEngine(HIDDEN_MIXED, reports_mixing=True)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CalibrationError) as caught:
                calibrate_into(directory, engine)
            out = Path(directory) / "profile.json"
            self.assertFalse(out.exists())
            phases = {r["phase"] for r in measured(directory) if r["residents"]}
        self.assertIn("too few mixed cases", str(caught.exception))
        self.assertEqual(phases, {"discarded"})

    def test_runs_whose_residents_cannot_all_start_are_discarded(self) -> None:
        """Residents that end before every one has started, as on an engine that
        cannot hold them all at once, leave no passes to read: each run is
        discarded and the sweep goes on, so with no mixed case left, nothing is
        fit."""
        with (
            mock.patch.object(Calibrator, "resident_budget", lambda self, r, c: 2),
            tempfile.TemporaryDirectory() as directory,
        ):
            with self.assertRaises(CalibrationError) as caught:
                calibrate_into(directory, FakeEngine(HIDDEN_MIXED, mixed=True))
            rows = measured(directory)
        self.assertIn("too few mixed cases", str(caught.exception))
        probes = [r for r in rows if r["residents"]]
        self.assertEqual(len(probes), 6 * SMALL_SWEEP.repeats)
        self.assertEqual({r["phase"] for r in probes}, {"discarded"})

    def test_one_batch_rows_on_a_mixing_engine_measure_mixed_passes_live(
        self,
    ) -> None:
        engine = FakeEngine(HIDDEN_MIXED, mixed=True)
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, engine, benchmark_rows(HIDDEN_MIXED))
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(replace(HIDDEN_MIXED, prefill_cached_token_ms=0.0)),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertTrue(profile.provenance["validation"]["passed"])


def calibrate_llama(
    engine: FakeLlamaServer, sweep: Sweep = LLAMA_SWEEP
) -> tuple[Profile, list[Row]]:
    """The profile calibrated against the fake llama-server, and every run."""

    async def go() -> tuple[Profile, list[Row]]:
        local = engine.upstream()
        calibrator = Calibrator(
            LlamaCpp(local),
            "fake-model",
            VOCAB,
            "chat",
            sweep=sweep,
            layout={"layout": "full"},
        )
        try:
            return await calibrator.run(None), calibrator.rows
        finally:
            await local.aclose()

    return asyncio.run(go())


class SlowWhile:
    """A step model whose passes take three times as long while slow() holds."""

    def __init__(self, step: StepModel, slow: Callable[[], bool]) -> None:
        self.step, self.slow = step, slow

    def __getattr__(self, name: str) -> Any:
        value = getattr(self.step, name)
        if not (callable(value) and name.endswith("_ms")):
            return value
        return lambda *args: value(*args) * (3.0 if self.slow() else 1.0)


class OneSlowProbe(FakeLlamaServer):
    """The fake llama-server, three times slower through the first probe of a
    length, as where a real one places a prompt's cells can slow its passes."""

    def __init__(self, step: StepModel, probe_len: int) -> None:
        super().__init__(step)
        self.probe_len = probe_len
        self.slow_task: FakeTask | None = None
        self.step = SlowWhile(
            step, lambda: any(t is self.slow_task for t in self.tasks.values())
        )

    def submit(self, body: dict) -> FakeTask:
        task = super().submit(body)
        if self.slow_task is None and len(body["prompt"]) == self.probe_len:
            self.slow_task = task
        return task


class DearBesideDeep:
    """A step model whose mixed passes cost four times as much beside requests
    decoding with more than 10,000 KV tokens, as an engine that strays from its
    fit beside a full pool."""

    def __init__(self, step: StepModel) -> None:
        self.step = step

    def __getattr__(self, name: str) -> Any:
        return getattr(self.step, name)

    def mixed_decode_ms(self, residents: int, kv_tokens: int) -> float:
        cost = self.step.mixed_decode_ms(residents, kv_tokens)
        return cost * (4.0 if kv_tokens > 10_000 else 1.0)

    def mixed_attention_ms(self, prompt_tokens: int, kv_tokens: int) -> float:
        cost = self.step.mixed_attention_ms(prompt_tokens, kv_tokens)
        return cost * (4.0 if kv_tokens > 10_000 else 1.0)


class LlamaServer(unittest.TestCase):
    def test_recovers_a_decode_step_measured_by_resident_count(self) -> None:
        """llama.cpp's decode step is no line in its residents: it multiplies up to
        8 rows by one kind of kernel and more by another, so a step can shorten as
        a resident joins. The sweep runs each resident count of its decode rows
        with short prompts, the fit holds the step's cost at each, beside the line
        every engine gets, and a count off the grid is read off its neighbors."""
        points = (
            (1, 12.0),
            (2, 17.0),
            (3, 22.0),
            (4, 27.0),
            (6, 35.0),
            (7, 28.0),
            (8, 30.0),
        )
        hidden = replace(LLAMA_HIDDEN, decode_rows_ms=points)
        sweep = replace(
            LLAMA_SWEEP,
            decode_rows=(1, 2, 3, 4, 6, 7, 8),
            decode_row_len=200,
            decode_row_holdouts=(5,),
        )
        profile, rows = calibrate_llama(FakeLlamaServer(hidden), sweep)
        fitted = profile.step.decode_rows_ms
        self.assertEqual([count for count, _ in fitted], [c for c, _ in points])
        np.testing.assert_allclose(
            [ms for _, ms in fitted], [ms for _, ms in points], rtol=1e-6
        )
        self.assertAlmostEqual(
            profile.step.decode_kv_attention_work_ms,
            hidden.decode_kv_attention_work_ms,
        )
        runs = [r for r in rows if r.phase == "decode" and r.input_len == 200]
        self.assertEqual(sorted({r.batch_size for r in runs}), [1, 2, 3, 4, 6, 7, 8])
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        decode = validation["decode"]
        self.assertLess(decode["max_error"], 1e-6)
        self.assertEqual(decode["over_target"], [])
        self.assertTrue(
            any(r.phase == "holdout" and r.batch_size == 5 for r in rows), rows
        )
        # A plan takes the longest step of at most its residents.
        self.assertAlmostEqual(
            profile.decode_ms(7, 0), 35.0 + profile.margins_ms["decode"]
        )

    def test_a_line_engine_measures_no_decode_rows(self) -> None:
        """A line in the residents is the default: an engine that keeps to one runs
        none of the sweep's decode rows, and its profile holds no points."""
        sweep = replace(
            SMALL_SWEEP,
            decode_rows=(1, 2, 3),
            decode_row_len=200,
            decode_row_holdouts=(4,),
        )
        engine = FakeEngine(HIDDEN)

        async def go() -> tuple[Profile, list[Row]]:
            local = engine.upstream()
            calibrator = Calibrator(
                Sglang(local), "fake-model", VOCAB, "chat", sweep=sweep
            )
            try:
                return await calibrator.run(None), calibrator.rows
            finally:
                await local.aclose()

        profile, rows = asyncio.run(go())
        self.assertEqual(profile.step.decode_rows_ms, ())
        self.assertNotIn("decode", profile.provenance["validation"])
        self.assertFalse(any(r.input_len == 200 for r in rows))

    def test_recovers_the_step_model_from_the_passes_llama_server_runs(self) -> None:
        """llama-server decodes in every pass and fills the rest of the batch size
        with prompt pieces in slot order, so a batch's prompts that finish early
        decode beside the others, at less than a decode step, where the prompt
        tokens also attend over their KV; the fit times each case's passes as the
        router plans them, and each prompt runs in the slot that holds its planted
        prefix. Probes beside decoding requests give the mixed margin, the batches
        whose prompts never decode beside each other the prefill margin, and the
        rest, which the router never sends, none."""
        profile, rows = calibrate_llama(FakeLlamaServer(LLAMA_HIDDEN))
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(LLAMA_HIDDEN),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertEqual(
            profile.margins_ms, {"prefill": 0.0, "decode": 0.0, "mixed": 0.0}
        )
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        # A probe sent as a resident's token comes joins the pass after next, as
        # the engine formed the next as it sent that token, and is predicted so.
        self.assertEqual(profile.steps_ahead, 1)
        self.assertEqual(validation["uncovered"], [], validation)
        fits = [r for r in rows if r.phase == "fit" and not r.residents]
        decoding = [
            r
            for r in fits
            if profile.block_terms(r.prompts, r.output_len)["mixed_decode_overhead_ms"]
        ]
        self.assertTrue(0 < len(decoding) < len(fits))
        probes = [r for r in rows if r.phase == "fit" and r.residents]
        self.assertTrue(probes)
        residuals = profile.provenance["residuals"]
        self.assertEqual(
            residuals["mixed_pass_ms"]["count"],
            sum(len(r.pass_latencies) - 2 for r in probes),
        )
        self.assertEqual(residuals["prefill_ms"]["count"], len(fits) - len(decoding))
        self.assertEqual(
            (
                profile.chunk_size_tokens,
                profile.max_running_requests,
                profile.context_tokens,
                profile.kv_capacity_tokens,
            ),
            (N_BATCH, 8, 4_096, 8 * 4_096),
        )
        self.assertTrue(profile.mixes and profile.slot_order)
        self.assertEqual(profile.provenance["engine"]["n_batch"], N_BATCH)

    def test_prompts_whose_streams_end_leave_the_passes_after(self) -> None:
        """At a small batch size, a batch's first prompts finish their 8-token
        streams while its last still prefill, and leave the passes after: the fit
        counts their decoding only while they stream."""
        profile, _ = calibrate_llama(
            FakeLlamaServer(LLAMA_HIDDEN, n_batch=64),
            replace(LLAMA_SWEEP, output_len=8),
        )
        # The hidden model's zero per-prompt cost comes back as roundoff of a few
        # 1e-12 ms here.
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(LLAMA_HIDDEN),
            rtol=1e-6,
            atol=1e-9,
        )
        self.assertTrue(profile.provenance["validation"]["passed"])

    def test_splits_a_prompts_last_tokens_as_the_engine_does(self) -> None:
        """A sliding-window model's prompts end in passes of their own, which the
        fit counts as the router plans them, and which leave a probe's last passes
        short: its passes are counted back from its first token."""
        profile, rows = calibrate_llama(FakeLlamaServer(LLAMA_HIDDEN, splits=(68, 4)))
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(LLAMA_HIDDEN),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertEqual(profile.tail_tokens, (68, 4))
        self.assertTrue(profile.provenance["validation"]["passed"])
        probes = [r for r in rows if r.residents and r.phase in ("fit", "holdout")]
        self.assertTrue(probes)
        self.assertEqual(
            {r.phase for r in rows if r.residents} - {"warmup"}, {"fit", "holdout"}
        )
        for r in probes:
            np.testing.assert_allclose(
                r.pass_latencies, r.predicted_pass_latencies, rtol=1e-9
            )

    def test_decode_runs_and_residents_plant_their_prompts(self) -> None:
        """Prompt tokens in a pass beside decoding streams attend over their KV, so a
        batch that decoded through its own prefill would cost the square of its
        tokens: the decode runs and the residents send their prompts first for one
        token each, and every stream that decodes while others prefill computes
        only its last PLANT_TAIL_TOKENS. A decode run's batch then reaches its last
        first token sooner than one of its prompts would prefill alone, and still
        decodes together for the sweep's output."""
        engine = FakeLlamaServer(LLAMA_HIDDEN)
        _, rows = calibrate_llama(engine)
        # Only the residents and the decode runs stream past the sweep's output.
        decoding = [
            (prompt, cached)
            for prompt, cached, max_tokens in engine.requests
            if max_tokens > LLAMA_SWEEP.output_len
        ]
        self.assertTrue(decoding)
        for prompt, cached in decoding:
            self.assertLessEqual(prompt - cached, PLANT_TAIL_TOKENS)
        decode = [r for r in rows if r.phase == "decode"]
        self.assertEqual(sorted(r.batch_size for r in decode), [1, 2, 3, 8])
        for row in decode:
            self.assertEqual(row.cached_len, row.input_len - PLANT_TAIL_TOKENS)
            alone_ms = LLAMA_HIDDEN.prefill_batch_ms([(row.input_len, 0)], N_BATCH)
            self.assertLess(1e3 * row.prefill_latency, alone_ms)
            self.assertGreaterEqual(len(row.decode_latencies), LLAMA_SWEEP.output_len)

    def test_every_run_starts_from_an_empty_cache(self) -> None:
        """Where llama-server places a prompt's cells decides how much of the KV
        beside it a mixed pass pays for, and a pool that earlier runs left holes in
        can place it anywhere: every run, batch, decode, mixed, and holdout alike,
        flushes the engine's cache before it sends anything, on SGLang too."""
        llama = FakeLlamaServer(LLAMA_HIDDEN)
        flushed_at: list[int] = []

        async def go() -> list[Row]:
            local = llama.upstream()
            adapter = LlamaCpp(local)
            calibrator = Calibrator(
                adapter,
                "fake-model",
                VOCAB,
                "chat",
                sweep=LLAMA_SWEEP,
                layout={"layout": "full"},
            )
            flush = adapter.flush

            async def counted() -> bool:
                flushed_at.append(len(calibrator.rows))
                return await flush()

            adapter.flush = counted
            try:
                await calibrator.run(None)
                return calibrator.rows
            finally:
                await local.aclose()

        rows = asyncio.run(go())
        self.assertEqual(flushed_at, list(range(len(rows))))
        self.assertTrue(any(r.residents for r in rows))
        sglang = FakeEngine(HIDDEN)
        with tempfile.TemporaryDirectory() as directory:
            calibrate_into(directory, sglang)
            runs = len(measured(directory))
        self.assertEqual(sglang.flushes, runs)

    def test_a_mixed_holdout_is_judged_by_its_median_run(self) -> None:
        """Where the engine places a prompt's cells can make one run's passes several
        times slower than an identical run's: each mixed holdout runs three times
        and validation judges the run with the median first token, so one slow run
        neither fails the profile nor moves its errors."""
        # A probe beside the holdout's 3 residents fills three passes of the batch
        # size less a row each, a length no other probe has.
        engine = OneSlowProbe(LLAMA_HIDDEN, probe_len=3 * (N_BATCH - 3))
        profile, rows = calibrate_llama(engine)
        runs = [r for r in rows if r.phase == "holdout" and r.residents == 3]
        self.assertEqual(len(runs), LLAMA_SWEEP.mixed_holdout_runs)
        slow, *rest = runs
        self.assertGreater(
            slow.prefill_latency, 2 * max(r.prefill_latency for r in rest)
        )
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        self.assertEqual((validation["max_error"], validation["uncovered"]), (0.0, []))

    def test_the_deep_mixed_holdout_is_recorded_outside_the_verdict(self) -> None:
        """Beside a full engine the passes can stray far from the fit, as llama.cpp's
        do where a prompt's cells land: the deep holdout records how far, with the
        points its margins leave uncovered, but counts toward neither the verdict
        nor its errors."""
        profile, _ = calibrate_llama(FakeLlamaServer(DearBesideDeep(LLAMA_HIDDEN)))
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        self.assertEqual((validation["max_error"], validation["uncovered"]), (0.0, []))
        deep = validation["deep"]
        self.assertEqual(deep["case"], "4 residents x 3481")
        self.assertGreater(deep["max_error"], 0.5)
        self.assertTrue(deep["uncovered"])

    def test_a_deep_mixed_holdout_checks_the_fit_far_past_the_cases(self) -> None:
        """Plans beside a full engine reach far more resident KV than the mixed cases
        give, where prompt tokens attending over it cost the most: validation runs
        one mixed holdout whose residents hold half the KV pool's share, predicts
        its passes and first token as exactly as the rest, and records its case
        and largest error."""
        profile, rows = calibrate_llama(FakeLlamaServer(LLAMA_HIDDEN))
        holdouts = [r for r in rows if r.phase == "holdout" and r.residents]
        deep = max(holdouts, key=lambda r: r.residents * r.resident_len)
        # Half the 27,852-token share of the 8 slots' 32,768, among 4 residents.
        self.assertEqual((deep.residents, deep.resident_len), (4, 3_481))
        cases = [r for r in rows if r.phase == "fit" and r.residents]
        deepest_case = max(r.residents * r.resident_len for r in cases)
        self.assertGreater(deep.residents * deep.resident_len, deepest_case)
        np.testing.assert_allclose(
            deep.pass_latencies, deep.predicted_pass_latencies, rtol=1e-9
        )
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        self.assertEqual(
            validation["deep"],
            {"case": "4 residents x 3481", "max_error": 0.0, "uncovered": []},
        )


class PassSizes(unittest.TestCase):
    def test_the_guide_brackets_the_largest_pass_within_a_tpot(self) -> None:
        """A full pass costs its 10 ms overhead, 0.04 ms per prompt token, and its
        rows' mixed decode cost with the 1.1 ms mixed margin: beside one request
        holding nothing, 972 tokens fit in the 50 ms TPOT, and beside the cap of 8
        holding 80,000 tokens, 950; the launched 512 take 31.6 and 32.5 ms."""
        step = StepModel(
            prefill_batch_overhead_ms=0.0,
            prefill_token_work_ms=0.04,
            prefill_attention_work_ms=0.0,
            decode_step_overhead_ms=2.0,
            decode_token_work_ms=1.0,
            decode_kv_attention_work_ms=0.0,
            prefill_chunk_overhead_ms=10.0,
            mixed_decode_overhead_ms=0.0,
            mixed_decode_token_work_ms=0.05,
            mixed_decode_kv_attention_work_ms=1e-5,
        )
        profile = Profile(
            name="guide",
            workload="chat",
            step=step,
            slo=NEW_SLO,
            provider=NO_PROVIDER,
            kv_capacity_tokens=100_000,
            context_tokens=10_000,
            max_running_requests=8,
            chunk_size_tokens=512,
            mixed_batches=True,
            margins_ms={"mixed": 1.1},
        )
        self.assertEqual(
            pass_sizes(profile, 4_096),
            {
                "tpot_ms": 50.0,
                "launched": 512,
                "prompt_tokens": 4_096,
                "light": {
                    "running": 1,
                    "kv_tokens": 0,
                    "launched_pass_ms": 31.6,
                    "largest_within_tpot": 972,
                },
                "heavy": {
                    "running": 8,
                    "kv_tokens": 80_000,
                    "launched_pass_ms": 32.5,
                    "largest_within_tpot": 950,
                },
            },
        )
        # Prefilling first, running requests pause for a whole prefill.
        self.assertEqual(pass_sizes(replace(profile, mixed_batches=False), 4_096), {})


class RowsFromAFile(unittest.TestCase):
    def test_one_batch_rows_are_fit_and_validated_against_the_live_engine(
        self,
    ) -> None:
        engine = FakeEngine(HIDDEN)
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, engine, benchmark_rows(HIDDEN))
        # The rows have no cached prefixes, so the reused-token term stays zero.
        np.testing.assert_allclose(
            coefficients(profile.step),
            coefficients(replace(HIDDEN, prefill_cached_token_ms=0.0)),
            rtol=1e-6,
            atol=1e-12,
        )
        self.assertTrue(profile.provenance["validation"]["passed"])
        # The engine served the holdouts and nothing else.
        self.assertEqual(engine.served, sum(b for b, _ in SMALL_SWEEP.holdouts))

    def test_rows_that_mispredict_the_engine_fail_validation(self) -> None:
        slower = StepModel(
            **{k: 2 * v for k, v in asdict(HIDDEN).items() if v is not None}
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CalibrationError) as caught:
                calibrate_into(directory, FakeEngine(HIDDEN), benchmark_rows(slower))
            out = Path(directory) / "profile.json"
            self.assertFalse(out.exists())
            written = measurements_path(out).read_text().splitlines()
        self.assertIn("validation failed", str(caught.exception))
        self.assertEqual(len(written), 9 + len(SMALL_SWEEP.holdouts))

    def test_holdouts_past_the_margins_are_recorded_not_refused(self) -> None:
        """Rows from an engine 3% faster fit with no residuals, so every live holdout
        runs past prediction plus margin, by noise rather than misfit: the profile
        is written, with the overruns in its provenance."""
        faster = StepModel(
            **{k: 0.97 * v for k, v in asdict(HIDDEN).items() if isinstance(v, float)}
        )
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(
                directory, FakeEngine(HIDDEN), benchmark_rows(faster)
            )
        validation = profile.provenance["validation"]
        self.assertTrue(validation["passed"], validation)
        self.assertEqual(validation["coverage"], 0.0)

    def test_decode_steps_past_the_tpot_set_no_decode_margin(self) -> None:
        """A case whose decode steps run twice the model's, at a KV the fit prices
        past the TPOT, holds steps the router plans only on slack: its error is
        recorded apart from the decode margin, until a TPOT that admits its steps
        puts it in."""
        excess_ms = HIDDEN.decode_step_ms(8, 8 * (2_048 - 1 + 8))
        self.assertGreater(excess_ms, NEW_SLO.tpot_ms)
        rows = [*benchmark_rows(HIDDEN), benchmark_row(HIDDEN, 8, 2_048, 2.0)]
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, FakeEngine(HIDDEN), rows)
        residuals = profile.provenance["residuals"]
        self.assertEqual(residuals["decode_ms"]["count"], 9)
        self.assertEqual(residuals["decode_past_tpot_ms"]["count"], 1)
        self.assertAlmostEqual(
            residuals["decode_past_tpot_ms"]["max"], excess_ms, delta=0.01 * excess_ms
        )
        self.assertLess(profile.margins_ms["decode"], 0.1 * excess_ms)
        lenient = replace(NEW_SLO, tpot_ms=4 * excess_ms)
        with (
            mock.patch("llm_nimbus.calibrate.NEW_SLO", lenient),
            tempfile.TemporaryDirectory() as directory,
        ):
            profile = calibrate_into(directory, FakeEngine(HIDDEN), rows)
        self.assertNotIn("decode_past_tpot_ms", profile.provenance["residuals"])
        self.assertGreater(profile.margins_ms["decode"], 0.5 * excess_ms)

    def test_chunks_the_engine_merged_still_time_every_step(self) -> None:
        """An engine that falls behind sends two steps' tokens in one chunk; the
        running output count spreads them, so the fit still sees one step's time."""
        with tempfile.TemporaryDirectory() as directory:
            profile = calibrate_into(directory, FakeEngine(HIDDEN, merge=2))
        for name in ("decode_step_overhead_ms", "decode_token_work_ms"):
            fitted, hidden = getattr(profile.step, name), getattr(HIDDEN, name)
            self.assertAlmostEqual(fitted, hidden, delta=0.02 * hidden, msg=name)

    def test_too_few_rows_cannot_be_fit(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(CalibrationError) as caught,
        ):
            calibrate_into(directory, FakeEngine(HIDDEN), benchmark_rows(HIDDEN)[:2])
        self.assertIn("too few measurements", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
