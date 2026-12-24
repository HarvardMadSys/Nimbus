"""A caller that streams from the engine itself, over a real Unix socket."""

from __future__ import annotations

import asyncio
import math
import os
import socket
import tempfile
import time
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

import httpx
import msgspec

from llm_nimbus.server import leases
from llm_nimbus.server.__main__ import main, parse_args
from llm_nimbus.server.engines import Engine, LlamaCpp
from llm_nimbus.server.leases import (
    Acquire,
    AcquireError,
    Admitted,
    CancelAcquire,
    ClientLease,
    Complete,
    DeclinedFrame,
    FirstToken,
    Heartbeat,
    LeaseClient,
    Progress,
    Release,
    Renewed,
    Revoked,
    Sent,
    encode,
    read_payload,
)
from llm_nimbus.server.service import CALLER_ID_LENGTH, Service
from tests.server.fixtures import PROFILE, declining_service, service_for
from tests.server.test_engines import run, stored
from tests.server.test_server import (
    PausedStream,
    SlowTokenizer,
    serving,
    store_prefix,
    until,
)


@contextmanager
def paused_writer(writer: asyncio.StreamWriter):
    """Hold writes above WRITE_HIGH until resume is set."""
    resume = asyncio.Event()
    with (
        mock.patch.object(
            writer.transport,
            "get_write_buffer_size",
            return_value=leases.WRITE_HIGH + 1,
        ) as size,
        mock.patch.object(writer, "drain", side_effect=resume.wait) as drain,
    ):
        yield resume, size, drain


class Leases(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Keep the path within macOS's 104 bytes for AF_UNIX.
        folder = self.enterContext(tempfile.TemporaryDirectory(dir="."))
        self.path = Path(os.path.relpath(folder)) / "run" / "leases.sock"

    async def start(
        self, service: Service | None = None, *, idle: float = 300.0
    ) -> Service:
        if service is None:
            # Leave room for 50 concurrent streams in the transport tests.
            service = service_for()
            service.profile = replace(
                PROFILE, slo=replace(PROFILE.slo, output_allowance_tokens=128)
            )
        service.lease_socket = self.path
        service.lease_idle_timeout_s = idle
        await service.start()
        self.addAsyncCleanup(service.stop)
        return service

    async def wire(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        reader, writer = await asyncio.open_unix_connection(self.path)
        self.addAsyncCleanup(writer.wait_closed)
        self.addCleanup(writer.close)
        hello = msgspec.msgpack.decode(await read_payload(reader))
        self.assertEqual(hello[:2], ["hello", 1])
        return reader, writer

    async def test_only_sglang_can_take_leases(self) -> None:
        args = ["--profile", "profile", "--engine-url", "http://e", "--lease-socket"]
        path = str(self.path)
        for cls in (Engine, LlamaCpp):
            with self.subTest(engine=cls.name):
                with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                    parse_args([*args, path, "--engine", cls.name])
                self.assertEqual(error.exception.code, 2)
                service = service_for()
                service.engine = cls(service.local)
                with self.assertRaisesRegex(ValueError, "sglang"):
                    Service(
                        PROFILE,
                        service.engine,
                        None,
                        service.telemetry,
                        policy="eager",
                        model="test",
                        poll_interval_s=0,
                        lease_socket=self.path,
                    )
                with self.assertRaisesRegex(ValueError, "sglang"):
                    await self.start(service)
                self.assertFalse(self.path.exists())
        self.assertEqual(parse_args([*args, path]).lease_socket, self.path)
        for extra in (
            [""],
            ["."],
            ["unix://a"],
            ["a/"],
            ["a\x00b"],
            [path, "--listen", f"unix://{path}"],
            [path, "--lease-idle-timeout", "-1"],
            [path, "--lease-idle-timeout", "nan"],
            [path, "--lease-idle-timeout", "inf"],
        ):
            with (
                self.subTest(extra=extra),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                parse_args([*args, *extra])

    async def test_both_sockets_are_bound_before_startup_and_only_ours_are_removed(
        self,
    ) -> None:
        http = self.path.with_name("http.sock")
        profile = self.path.parent.parent / "profile.json"
        PROFILE.write(profile)
        args = [
            "--profile",
            str(profile),
            "--engine-url",
            "http://e",
            "--listen",
            f"unix://{http}",
            "--lease-socket",
            str(self.path),
        ]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as replacement:

            def serve(app, **options):
                self.assertTrue(http.is_socket() and self.path.is_socket())
                self.assertIn("fd", options)
                self.path.unlink()
                replacement.bind(str(self.path))

            with (
                mock.patch("llm_nimbus.server.__main__.Tokenizer"),
                mock.patch("llm_nimbus.server.__main__.Upstream"),
                mock.patch("llm_nimbus.server.__main__.uvicorn.run", side_effect=serve),
            ):
                main(args)
            self.assertFalse(http.exists())
            before = self.path.lstat()
        with self.assertRaisesRegex(SystemExit, "cannot bind Unix socket"):
            main(args)
        self.assertFalse(http.exists())
        self.assertTrue(os.path.samestat(before, self.path.lstat()))

    async def test_an_open_listener_leaves_a_replacement_socket_alone(self) -> None:
        service = service_for()
        service.lease_socket = self.path
        await service.start()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as replacement:
            self.path.unlink()
            replacement.bind(str(self.path))
            before = self.path.lstat()
            await service.stop()
            self.assertTrue(os.path.samestat(before, self.path.lstat()))

    async def test_failed_startup_probes_release_the_socket(self) -> None:
        for stage in ("info", "contract_problems", "_probe_tokenizer"):
            service = service_for()
            target = service.engine if stage == "info" else service
            with (
                self.subTest(stage=stage),
                mock.patch.object(target, stage, side_effect=RuntimeError(stage)),
                self.assertRaisesRegex(RuntimeError, stage),
            ):
                await self.start(service)
            self.assertFalse(self.path.exists())
            self.assertTrue(service.local.http.is_closed)
        await self.start()

    async def test_only_the_boot_and_connection_that_took_the_lease_can_use_it(
        self,
    ) -> None:
        first = service_for()
        first.lease_socket = self.path
        await first.start()
        try:
            async with LeaseClient(self.path) as client:
                old = await client.acquire(ids=[1])
                self.assertEqual(old.lease_id, f"{first.boot_id}:r1")
        finally:
            await first.stop()
        self.assertFalse(self.path.exists())
        service = await self.start()
        self.assertNotEqual(service.boot_id, first.boot_id)
        async with LeaseClient(self.path) as owner, LeaseClient(self.path) as other:
            new = await owner.acquire(ids=[1])
            self.assertEqual(new.lease_id, f"{service.boot_id}:r1")
            for client, wrong in ((other, new.lease_id), (owner, old.lease_id)):
                for frame in (
                    Sent(wrong),
                    FirstToken(wrong),
                    Progress([(wrong, 4)]),
                    Complete(wrong, 9),
                    Release(wrong, abort=True),
                ):
                    client.writer.write(encode(frame))
                # A reply on this same connection follows every frame above.
                self.assertIsInstance(await client.acquire(ids=[]), AcquireError)
            entry = service.leases["r1"]
            self.assertEqual(
                (entry.status, entry.reported_tokens, entry.sent_ms),
                ("active", 0, math.inf),
            )
            new.complete(2)
        await until(lambda: not service.leases)
        self.assertEqual(
            [(r.decision, r.output_tokens) for r in service.telemetry.records],
            [("admitted", 2)],
        )

    async def test_the_four_prompt_forms_claim_their_own_ids(self) -> None:
        service = await self.start()
        store_prefix(service.engine)
        high = 2**64 - 1
        messages = [{"role": "user", "content": "hi"}]
        tool = {"type": "function", "function": {"name": "f"}}
        with (
            mock.patch.object(
                service.engine, "claim", wraps=service.engine.claim
            ) as claim,
            mock.patch.object(
                service.tokenizer, "chat_ids", wraps=service.tokenizer.chat_ids
            ) as chat,
        ):
            async with LeaseClient(self.path) as client:
                results = await asyncio.gather(
                    client.acquire(ids=[1, 2, high]),
                    client.acquire(prompt_tokens=12, prefix_ids=[1, 2, 3]),
                    client.acquire(prompt="hello"),
                    client.acquire(
                        messages=messages,
                        tools=[tool],
                        tool_choice=tool,
                        chat_template_kwargs={"thinking": True},
                        reasoning_effort="high",
                        response_format={"type": "json_object"},
                        parallel_tool_calls=False,
                    ),
                    client.acquire(prompt_tokens=4),
                )
                self.assertEqual([r.prompt_tokens for r in results], [3, 12, 5, 7, 4])
                self.assertEqual(
                    [r.cached_tokens_estimated for r in results], [2, 2, 0, 0, 0]
                )
                self.assertEqual(len({r.request_id for r in results}), 5)
                for result, ids in zip(
                    results,
                    ([1, 2, high], [1, 2, 3], list(range(5)), list(range(7)), []),
                ):
                    claim.assert_any_call(result.request_id, ids, result.prompt_tokens)
                    self.assertEqual(service.leases[result.request_id].ids, ())
                    self.assertEqual(
                        result.engine_fields,
                        {"rid": service.engine.rids[result.request_id]},
                    )
                    result.complete(1)
            chat.assert_called_once_with(
                messages,
                {"thinking": True, "reasoning_effort": "high"},
                service.engine.rendered_tools([tool]),
            )
            self.assertEqual(claim.call_count, 5)
        await until(lambda: not service.leases)
        self.assertEqual(service.driver.completed, 5)

    async def test_an_invalid_acquire_costs_only_its_own_seq(self) -> None:
        service = await self.start()
        with self.assertRaises(TypeError):
            Acquire(1, prompt_tokens=5, cached_tokens=5)
        async with LeaseClient(self.path) as client:
            self.assertEqual(
                await client.acquire(prompt_tokens=1, prefix_ids=[1, 2]),
                AcquireError(1, 400, "prefix_ids cannot exceed prompt_tokens"),
            )
            for fields in (
                {},
                {"ids": []},
                {"ids": [True]},
                {"ids": [-1]},
                {"ids": [2**64]},
                {"ids": [1], "prompt_tokens": 2},
                {"prompt_tokens": False},
                {"prompt_tokens": 0},
                {"prompt_tokens": 2, "prefix_ids": [False]},
                {"prefix_ids": [2], "prompt": "ab"},
                {"messages": []},
                {"prompt": ""},
                {"prompt_tokens": PROFILE.model_context},
                {"ids": [1], "max_tokens": PROFILE.model_context},
                {"ids": [1], "nimbus_sim": True},
                {"ids": [1], "max_tokens": True},
                {"ids": [1], "elapsed_ms": math.inf},
                {"ids": [1], "elapsed_ms": -1},
                {"ids": [1], "remote_ttft_fixed_ms": 0},
                {
                    "ids": [1],
                    "remote_ttft_fixed_ms": 5,
                    "remote_ttft_per_token_ms": math.inf,
                },
                {"ids": [1], "remote_ttft_ms": math.nan},
                {"ids": [1], "remote_ttft_ms": -1},
            ):
                with self.subTest(fields=fields):
                    error = await client.acquire(**fields)
                    self.assertIsInstance(error, AcquireError)
                    self.assertEqual(error.code, 400)
            image = {"role": "user", "content": [{"type": "image_url"}]}
            error = await client.acquire(messages=[image])
            self.assertEqual(error.code, 400)
            self.assertIn("prompt_tokens", error.message)
            self.assertIn("prefix_ids", error.message)
            service.tokenizer = None
            for fields in (
                {"prompt": "hi"},
                {"messages": [{"role": "user", "content": "hi"}]},
            ):
                self.assertEqual((await client.acquire(**fields)).code, 500)
            self.assertEqual(service.telemetry.records, [])
            valid = await client.acquire(prompt_tokens=4)
            self.assertIsInstance(valid, ClientLease)
            valid.release()

    async def test_the_deadline_counts_tokenization_and_the_callers_clock(self) -> None:
        service = service_for()
        service.tokenizer = SlowTokenizer()
        await self.start(service)
        async with LeaseClient(self.path) as client:
            before = service.now_ms()
            lease = await client.acquire(
                messages=[{"role": "user", "content": "hi"}],
                session_id="session",
                caller_request_id="x" * 200,
                elapsed_ms=12,
                remote_ttft_ms=40,
                remote_ttft_fixed_ms=10,
                remote_ttft_per_token_ms=2,
                max_tokens=3,
                nimbus_sim=True,
            )
            state = service.driver.requests[lease.request_id]
            self.assertGreater(state.allowance, 3)
            self.assertLessEqual(
                lease.ttft_left_ms, PROFILE.slo.ttft_fixed_ms - 12 - 45
            )
            lease.complete(3)
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertGreaterEqual(record.arrival_ms, before - 12)
        self.assertGreaterEqual(record.dispatch_ms - record.arrival_ms, 12 + 45)
        self.assertEqual(record.caller_request_id, "x" * CALLER_ID_LENGTH)
        self.assertEqual(
            (record.session_id, record.elapsed_ms, record.remote_ttft_ms),
            ("session", 12, 24),
        )

    async def test_the_ttft_budget_includes_the_acquires_wait_in_the_outbox(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            first = await client.acquire(ids=[1])
            with paused_writer(client.writer) as (resume, size, _):
                first.sent()
                pending = asyncio.create_task(client.acquire(ids=[2], elapsed_ms=12))
                await until(lambda: bool(client._outbox))
                queued = service.now_ms()
                self.assertEqual(len(service.leases), 1)
                await asyncio.sleep(0.55)
                size.return_value = 0
                resume.set()
                second = await asyncio.wait_for(pending, 1)
            self.assertLessEqual(
                second.ttft_left_ms, PROFILE.slo.ttft_fixed_ms - 550 - 12
            )
            second.release()
            first.release()
        record = next(
            r for r in service.telemetry.records if r.request_id == second.request_id
        )
        self.assertLessEqual(record.arrival_ms, queued - 12 + 1)
        self.assertEqual(record.elapsed_ms, 12)

    async def test_acquire_ignores_a_missing_or_future_send_time(self) -> None:
        service = await self.start()
        reader, writer = await self.wire()
        for seq, stamp in enumerate((0, 2**64 - 1)):
            before = service.now_ms()
            writer.write(encode(Acquire(seq, ids=[1], sent_mono_ns=stamp)))
            grant = leases.REPLIES.decode(await read_payload(reader))
            state = service.driver.requests[grant.request_id]
            self.assertGreaterEqual(state.arrival_ms, before)
            self.assertLessEqual(state.arrival_ms, service.now_ms())
            writer.write(encode(Release(grant.lease_id)))

    async def test_a_decline_spends_its_budget_while_the_client_is_not_reading(
        self,
    ) -> None:
        service = service_for()
        service.profile = replace(PROFILE, context_tokens=100, model_context_tokens=200)
        await self.start(service)
        async with LeaseClient(self.path) as client:
            transport = client.writer.transport
            transport.pause_reading()
            try:
                pending = asyncio.create_task(
                    client.acquire(prompt_tokens=101, max_tokens=1, elapsed_ms=500)
                )
                await until(lambda: bool(service.telemetry.records))
                await asyncio.sleep(0.03)
                before = time.monotonic_ns()
            finally:
                transport.resume_reading()
            decline = await pending
            after = time.monotonic_ns()
            self.assertIsInstance(decline, DeclinedFrame)
            deadline = decline.deadline_mono_ns
            self.assertGreater(deadline, 0)
            self.assertLess(decline.ttft_left_ms, -20)
            self.assertLessEqual(decline.ttft_left_ms, (deadline - before) / 1_000_000)
            self.assertGreaterEqual(
                decline.ttft_left_ms, (deadline - after) / 1_000_000
            )
        old = msgspec.msgpack.encode(["declined", 1, "r1", "declined_at_cutoff", 2.5])
        self.assertEqual(
            leases.REPLIES.decode(old),
            DeclinedFrame(1, "r1", "declined_at_cutoff", 2.5),
        )

    async def test_a_decline_can_still_report_a_budget_beyond_the_wire_clock(
        self,
    ) -> None:
        service = service_for()
        service.profile = replace(PROFILE, context_tokens=100, model_context_tokens=200)
        await self.start(service)
        async with LeaseClient(self.path) as client:
            for elapsed in (1e14, 1e305):
                decline = await client.acquire(
                    prompt_tokens=101, max_tokens=1, elapsed_ms=elapsed
                )
                self.assertIsInstance(decline, DeclinedFrame)
                self.assertEqual(decline.deadline_mono_ns, 0)
                self.assertLess(decline.ttft_left_ms, 0)

    async def test_the_provider_line_and_the_two_contexts(self) -> None:
        service = service_for()
        service.profile = replace(
            PROFILE,
            context_tokens=100,
            model_context_tokens=200,
            provider=replace(
                PROFILE.provider, ttft_fixed_ms=0, ttft_per_input_token_ms=0
            ),
        )
        await self.start(service)
        async with LeaseClient(self.path) as client:
            self.assertEqual((await client.acquire(ids=[1])).code, 400)
            self.assertEqual(
                (await client.acquire(prompt_tokens=200, remote_ttft_ms=10)).code, 400
            )
            decline = await client.acquire(prompt_tokens=101, remote_ttft_ms=10)
            self.assertIsInstance(decline, DeclinedFrame)
            self.assertEqual(decline.decision, "declined_over_context")
            self.assertGreater(decline.ttft_left_ms, 0)
            lease = await client.acquire(
                ids=[1],
                max_tokens=5,
                remote_ttft_ms=math.inf,
                remote_ttft_fixed_ms=10,
                remote_ttft_per_token_ms=2,
            )
            self.assertEqual(
                service.driver.requests[lease.request_id].cutoff_ms, math.inf
            )
            lease.complete()
        await until(lambda: not service.leases)
        self.assertEqual(
            [r.decision for r in service.telemetry.records],
            ["declined_over_context", "admitted"],
        )
        self.assertEqual(service.telemetry.records[1].output_tokens, 0)

    async def test_failed_acquisition_frees_the_claim_and_keeps_the_connection(
        self,
    ) -> None:
        service = await self.start()
        store_prefix(service.engine)
        async with LeaseClient(self.path) as client:
            with (
                mock.patch.object(
                    service.engine, "acquire", side_effect=RuntimeError("no rid")
                ),
                self.assertLogs("nimbus", level="ERROR"),
            ):
                error = await client.acquire(ids=[1, 2, 3])
            self.assertEqual(error, AcquireError(1, 500, "no rid"))
            self.assertFalse(service.engine.claims)
            self.assertFalse(service.driver.requests)
            self.assertEqual(service.telemetry.records[0].decision, "failed")
            lease = await client.acquire(ids=[1])
            lease.release("failed", abort=True)
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["failed", "failed"]
        )

    async def test_retried_counts_and_the_time_the_request_was_written(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            key = lease.lease_id
            entry = service.leases[lease.request_id]
            lease.sent()
            await until(lambda: math.isfinite(entry.sent_ms))
            sent = entry.sent_ms
            await asyncio.sleep(0.005)
            lease.sent()
            lease.first_token()
            lease.first_token()
            for count in (3, 3, 5, 3):
                client.writer.write(encode(Progress([(key, count)])))
            await until(
                lambda: service.driver.requests[lease.request_id].generated >= 5
            )
            self.assertEqual(service.driver.requests[lease.request_id].generated, 5)
            lease.complete(cached_tokens_reported=1)
            lease.complete(10)
            lease.release(abort=True)
            client.writer.write(encode(Progress([(key, 8)])))
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertEqual(record.sent_ms, sent)
        self.assertLess(sent, record.token_ms[0])
        self.assertLess(sent, record.first_token_ms)
        self.assertEqual((record.output_tokens, len(record.token_ms)), (5, 5))
        self.assertEqual(record.cached_tokens_reported, 1)

    async def test_the_last_frame_carries_whatever_tokens_are_left(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            first, second, third = await asyncio.gather(
                *(client.acquire(ids=[i]) for i in range(3))
            )
            first.complete(4)
            second.first_token(2)
            second.progress(5)
            second.progress(3)
            second.complete()
            third.progress(6)
            third.release()
        await until(lambda: len(service.telemetry.records) == 3)
        records = {r.request_id: r for r in service.telemetry.records}
        for lease, count in ((first, 4), (second, 5), (third, 6)):
            record = records[lease.request_id]
            self.assertEqual(
                (record.output_tokens, len(record.token_ms)), (count, count)
            )
            self.assertTrue(math.isfinite(record.first_token_ms))
            self.assertEqual(record.sent_ms, record.token_ms[0])
        self.assertEqual(records[third.request_id].decision, "cancelled")

    async def test_invalid_reports_leave_the_lease_usable(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            key = lease.lease_id
            for bad in (
                FirstToken(key, 0),
                FirstToken(key, True),
                Progress([(key, False)]),
                Progress([(key, -1)]),
                Complete(key, True),
                Complete(key, -1),
                Release(key, "other"),
                CancelAcquire(lease.admitted.seq),
            ):
                client.writer.write(encode(bad))
            client.writer.write(
                encode(Progress([(key, True), (key, 2), (key, 2**64 - 1)]))
            )
            client.writer.write(
                encode(Progress([(key, 4), (key, 3)], [(False, 0), (0, 0)]))
            )
            lease.complete()
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertEqual((record.output_tokens, record.decision), (3, "admitted"))

    async def test_fifty_streams_in_one_turn_write_one_progress_frame(self) -> None:
        service = await self.start()
        frames = []

        async def observe(reader):
            payload = await read_payload(reader)
            raw = msgspec.msgpack.decode(payload)
            if raw[0] == "progress":
                frames.append(raw)
            return payload

        with mock.patch.object(leases, "read_payload", observe):
            async with LeaseClient(self.path) as client:
                streams = await asyncio.gather(
                    *(client.acquire(ids=[i]) for i in range(50))
                )
                for stream in streams:
                    stream.progress(3)
                    stream.progress(2)
                await until(
                    lambda: all(e.reported_tokens >= 3 for e in service.leases.values())
                )
                for stream in streams:
                    stream.complete()
        (frame,) = frames
        self.assertEqual(frame[:2], ["progress", [[s.lease_id, 3] for s in streams]])
        self.assertEqual(len(frame[2]), len(streams))
        self.assertTrue(all(first == last > 0 for first, last in frame[2]))

    async def test_a_committed_lease_loses_a_page_while_waiting(self) -> None:
        service = await self.start(service_for("certified_commit"))
        store_prefix(service.engine)
        async with LeaseClient(self.path) as client:
            first = await client.acquire(ids=[9] * 10, max_tokens=3)
            second = asyncio.create_task(
                client.acquire(
                    prompt_tokens=8, prefix_ids=[1, 2, 3], remote_ttft_ms=600
                )
            )
            await until(
                lambda: any(r.committed for r in service.driver.snapshot().waiting)
            )
            self.assertEqual(service.driver.requests["r2"].cached_tokens, 2)
            service.keep_connections()
            self.assertEqual(service.local.wanted, 0)
            service.engine.apply([{"type": "BlockRemoved", "block_hashes": [11]}])
            self.assertEqual(service.driver.requests["r2"].cached_tokens, 1)
            first.complete(3)
            held = await asyncio.wait_for(second, 2)
            self.assertEqual(
                (held.decision, held.cached_tokens_estimated), ("committed", 1)
            )
            held.complete(1)
        await until(lambda: not service.leases)
        self.assertEqual(service.telemetry.records[-1].cached_tokens_estimated, 1)

    async def test_hybrid_leases_refresh_full_matches_like_http_and_keep_states(
        self,
    ) -> None:
        service = await self.start()
        engine = service.engine
        engine.recurrent_model({"max_mamba_cache_size": 3})
        engine.apply([stored(i, None, (i,)) for i in range(1, 4)])
        async with LeaseClient(self.path) as one, LeaseClient(self.path) as two:
            a = await one.acquire(ids=[1, 9])
            self.assertEqual(a.cached_tokens_estimated, 1)
            engine.apply([stored(4, None, (4,))])
            self.assertEqual(engine.cached_prefix([1, 9]), 1)
            self.assertEqual(engine.cached_prefix([2, 9]), 0)
            self.assertEqual(engine.cached_prefix([3, 9]), 1)
            self.assertEqual(engine.cached_prefix([4, 9]), 1)

            other = await two.acquire(prompt_tokens=3, prefix_ids=[3])
            self.assertEqual(other.cached_tokens_estimated, 1)
            other.complete(1)
            await until(lambda: other.request_id not in service.leases)
            engine.apply([stored(5, None, (5,))])
            self.assertEqual(engine.cached_prefix([3, 9]), 0)
            self.assertEqual(engine.cached_prefix([1, 9]), 1)
            self.assertEqual(engine.cached_prefix([4, 9]), 1)
            self.assertEqual(engine.cached_prefix([5, 9]), 1)
            a.first_token()
            a.complete()

    async def test_a_dropped_lease_still_lets_hybrid_mirror_record_new_states(
        self,
    ) -> None:
        service = await self.start()
        engine = service.engine
        engine.recurrent_model({"max_mamba_cache_size": 3})
        async with LeaseClient(self.path) as client:
            await client.acquire(ids=[1, 9])
        await until(lambda: not service.leases and not engine.aborts)
        engine.apply([stored(1, None, (1,)), stored(2, None, (2,))])
        self.assertEqual(engine.cached_prefix([1, 9]), 1)
        self.assertEqual(engine.cached_prefix([2, 9]), 1)

    async def test_eof_takes_back_the_running_request_and_the_waiting_claim(
        self,
    ) -> None:
        service = service_for("certified_commit")
        service.lease_socket = self.path
        service.lease_idle_timeout_s = 0
        async with serving(service) as http, LeaseClient(self.path) as client:
            store_prefix(service.engine)
            first = await client.acquire(ids=[9] * 10, max_tokens=3)
            pending = asyncio.create_task(
                client.acquire(ids=[1, 2, 3], remote_ttft_ms=600)
            )
            await until(lambda: "r2" in service.engine.claims)
            state = (await http.get("/router/state")).json()
            self.assertEqual(state["capabilities"], {"flush": True, "leases": True})
            self.assertEqual(
                (state["leases"], state["waiting"], state["in_flight"]), (2, 1, 1)
            )
            self.assertGreater(state["kv_reserved"], 0)
            self.assertEqual((await http.post("/router/flush")).status_code, 409)
            with mock.patch.object(service.local, "post") as post:
                client.writer.transport.abort()
                with self.assertRaises(ConnectionError):
                    await pending
                await until(lambda: not service.leases and not service.engine.aborts)
                post.assert_awaited_once_with("/abort_request", first.engine_fields)
            self.assertFalse(service.engine.rids)
            self.assertFalse(service.engine.claims)
            self.assertFalse(service.driver.requests)
            state = (await http.get("/router/state")).json()
            self.assertEqual((state["leases"], state["kv_reserved"]), (0, 0))
            with mock.patch.object(service.engine, "flush", return_value=True):
                self.assertEqual((await http.post("/router/flush")).status_code, 200)
        self.assertEqual(
            sorted((r.request_id, r.decision) for r in service.telemetry.records),
            [("r1", "cancelled"), ("r2", "cancelled")],
        )

    async def test_a_heartbeat_keeps_only_its_own_prefill_alive(self) -> None:
        service = await self.start(idle=0.1)
        async with LeaseClient(self.path) as client, LeaseClient(self.path) as other:
            quiet, busy = await asyncio.gather(
                client.acquire(ids=[1]), client.acquire(ids=[2])
            )
            with self.assertLogs("nimbus", level="WARNING") as logs:
                async with asyncio.timeout(2):
                    while quiet.request_id in service.leases:
                        busy.heartbeat()
                        other.writer.write(encode(Heartbeat([quiet.lease_id])))
                        await asyncio.sleep(0.015)
            self.assertIn(quiet.lease_id, logs.output[-1])
            self.assertEqual(list(service.engine.rids), [busy.request_id])
            busy.complete(2)
        await until(lambda: not service.leases)
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["cancelled", "admitted"]
        )

    async def test_no_late_report_can_revive_a_grant_between_idle_scans(self) -> None:
        service = await self.start(idle=1)
        reader, writer = await self.wire()
        reports = (
            lambda key: Heartbeat([key]),
            Sent,
            FirstToken,
            lambda key: Progress([(key, 3)]),
            lambda key: Complete(key, 4),
            lambda key: Release(key, abort=True),
            lambda key: Release(key, "failed", output_tokens=3),
        )
        with (
            mock.patch.object(leases, "time") as clock,
            mock.patch.object(service.local, "post") as abort,
        ):
            for seq, report in enumerate(reports, 1):
                clock.monotonic_ns.return_value = 0
                writer.write(encode(Acquire(seq, ids=[1])))
                grant = leases.REPLIES.decode(await read_payload(reader))
                self.assertEqual(grant.expires_mono_ns, 1_000_000_000)
                clock.monotonic_ns.return_value = 1_001_000_000
                frame = report(grant.lease_id)
                with self.subTest(frame=frame), self.assertLogs("nimbus", "WARNING"):
                    writer.write(encode(frame) + encode(Acquire(-seq, ids=[])))
                    reply = leases.REPLIES.decode(
                        await asyncio.wait_for(read_payload(reader), 1)
                    )
                    self.assertEqual(reply, Revoked(grant.lease_id))
                    self.assertIsInstance(
                        leases.REPLIES.decode(await read_payload(reader)), AcquireError
                    )
                self.assertFalse(
                    service.leases or service.engine.rids or service.driver.requests
                )
                record = service.telemetry.records[-1]
                self.assertEqual(
                    (record.decision, record.output_tokens), ("cancelled", 0)
                )
                self.assertEqual(record.sent_ms, math.inf)
                abort.assert_awaited_with("/abort_request", grant.engine_fields)
            self.assertEqual(abort.await_count, len(reports))

    async def test_release_aborts_the_granted_rid_even_before_sent(self) -> None:
        service = await self.start()
        with mock.patch.object(service.local, "post") as post:
            async with LeaseClient(self.path) as client:
                grant = await client.acquire(ids=[1])
                client.writer.write(encode(Release(grant.lease_id, abort=True)))
                await until(lambda: not service.leases and not service.engine.aborts)
                post.assert_awaited_once_with("/abort_request", grant.engine_fields)
                self.assertFalse(service.engine.rids)

    async def test_shutdown_waits_for_a_completion_but_cancels_active_leases(
        self,
    ) -> None:
        service = service_for()
        service.step_window_ms = 50
        service.lease_socket = self.path
        await service.start()
        async with LeaseClient(self.path) as client:
            first, second = await asyncio.gather(
                client.acquire(ids=[1]), client.acquire(ids=[2])
            )
            first.complete(3)
            await until(lambda: service.leases[first.request_id].status == "completing")
            await asyncio.wait_for(service.stop(), 2)
        self.assertFalse(self.path.exists())
        self.assertFalse(service.leases)
        self.assertFalse(service.engine.rids)
        self.assertEqual(
            [(r.request_id, r.decision) for r in service.telemetry.records],
            [(second.request_id, "cancelled"), (first.request_id, "admitted")],
        )

    async def test_stop_flushes_a_long_window_at_now_without_firing_timers(
        self,
    ) -> None:
        service = service_for("lazy")
        service.step_window_ms = 60_000
        service.lease_socket = self.path
        await service.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            lease.complete(2)
            await until(lambda: service.leases[lease.request_id].status == "completing")
            # A waiting HTTP request's cutoff must not set the flush clock.
            stream = service.submit("completions", {}, [2], None)
            pending = asyncio.create_task(anext(stream, None))
            await until(lambda: bool(service.driver.snapshot().waiting))
            cutoff = service.driver.requests["r2"].cutoff_ms
            self.assertEqual(service.driver.wake_ms, cutoff)
            await asyncio.wait_for(service.stop(), 1)
            self.assertIsNone(await pending)
        self.assertLess(service.driver.snapshot().now_ms, cutoff)
        self.assertLessEqual(service.driver.snapshot().now_ms, service.now_ms())
        self.assertIsNone(service.driver.wake_handle)
        record, waiting = service.telemetry.records
        self.assertEqual((record.output_tokens, record.decision), (2, "admitted"))
        self.assertEqual(waiting.decision, "cancelled")
        self.assertFalse(service.driver.requests or service.live or service.leases)

    async def test_duplicate_seq_and_cancellation_while_the_router_holds_a_request(
        self,
    ) -> None:
        service = await self.start(service_for("lazy"))
        reader, writer = await self.wire()
        writer.write(encode(Acquire(1, ids=[1])))
        first = msgspec.msgpack.decode(await read_payload(reader), type=Admitted)
        second = encode(Acquire(2, ids=[2], remote_ttft_ms=math.inf))
        writer.write(second + second)
        error = msgspec.msgpack.decode(await read_payload(reader), type=AcquireError)
        self.assertEqual((error.seq, error.code), (2, 400))
        await until(lambda: bool(service.driver.snapshot().waiting))
        writer.write(encode(CancelAcquire(2)) + encode(CancelAcquire(2)))
        await until(lambda: not service.driver.snapshot().waiting)
        self.assertEqual(list(service.leases), [first.request_id])
        self.assertEqual([r.decision for r in service.telemetry.records], ["cancelled"])

    async def test_a_bad_frame_length_ends_only_its_connection(self) -> None:
        service = await self.start()
        for length in (0, leases.MAX_FRAME + 1):
            reader, writer = await self.wire()
            writer.write(encode(Acquire(1, ids=[1])))
            await read_payload(reader)
            writer.write(length.to_bytes(4, "big"))
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
            self.assertFalse(service.leases)
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["cancelled"] * 2
        )

    async def test_a_cancel_crossing_an_admission_releases_the_lease(self) -> None:
        service = await self.start()
        acquire = service.engine.acquire

        async def admit(*args, **kwargs):
            fields = await acquire(*args, **kwargs)
            # Cancel just after the server writes the admission, before the
            # client can read it. CancelAcquire alone arrives too late.
            asyncio.get_running_loop().call_soon(pending.cancel)
            return fields

        async with LeaseClient(self.path) as client:
            with mock.patch.object(service.engine, "acquire", admit):
                pending = asyncio.create_task(client.acquire(ids=[1]))
                with self.assertRaises(asyncio.CancelledError):
                    await pending
            await until(lambda: not service.leases)
            self.assertEqual(
                [r.decision for r in service.telemetry.records], ["cancelled"]
            )
            self.assertFalse(service.engine.rids)

    async def test_a_lease_leaves_no_room_for_a_waiting_http_stream(self) -> None:
        service = service_for("lazy")
        service.lease_socket = self.path
        service.profile = replace(PROFILE, max_running_requests=1)
        stream = PausedStream()
        async with (
            serving(service, stream) as http,
            LeaseClient(self.path) as client,
            asyncio.TaskGroup() as tasks,
        ):
            lease = await client.acquire(ids=[1])
            queued = tasks.create_task(
                http.post(
                    "/v1/completions",
                    json={"prompt": [2], "stream": True},
                    headers={"X-Nimbus-Remote-TTFT-Ms": "inf"},
                )
            )
            await until(lambda: bool(service.driver.snapshot().waiting))
            self.assertEqual(service.local.wanted, 0)
            lease.first_token()
            await until(lambda: bool(service.driver.snapshot().residents))
            self.assertEqual(service.local.wanted, 0)
            self.assertEqual(
                (await http.post("/router/flush")).json()["reason"],
                "the router holds 2 requests",
            )
            lease.complete()
            await stream.started.wait()
            stream.resume()
            self.assertEqual((await queued).headers["X-Nimbus-Local-Request-Id"], "r2")
            await until(lambda: not service.live)
            self.assertEqual(service.driver.completed, 2)

    async def test_shutdown_cancels_a_waiting_acquire_on_an_open_connection(
        self,
    ) -> None:
        service = service_for("lazy")
        service.lease_socket = self.path
        await service.start()
        client = await LeaseClient.connect(self.path)
        self.addAsyncCleanup(client.close)
        await client.acquire(ids=[1])
        pending = asyncio.create_task(client.acquire(ids=[2], remote_ttft_ms=math.inf))
        await until(lambda: bool(service.driver.snapshot().waiting))
        await asyncio.wait_for(service.stop(), 2)
        with self.assertRaises(ConnectionError):
            await pending
        self.assertFalse(service.leases)
        self.assertFalse(service.driver.requests)
        self.assertFalse(service.engine.rids)
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["cancelled"] * 2
        )

    async def test_a_cancelled_flush_holds_admissions_until_the_engine_replies(
        self,
    ) -> None:
        service = service_for()
        service.lease_socket = self.path
        sent, resume = asyncio.Event(), asyncio.Event()

        async def post(path):
            self.assertEqual(path, "/flush_cache")
            sent.set()
            await resume.wait()
            return httpx.Response(200)

        async with serving(service) as http, LeaseClient(self.path) as client:
            store_prefix(service.engine)
            with mock.patch.object(service.local.http, "post", post):
                flush = asyncio.create_task(http.post("/router/flush"))
                try:
                    await sent.wait()
                    pending = asyncio.create_task(client.acquire(ids=[1, 2, 3]))
                    await until(lambda: bool(client._pending))
                    flush.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await flush
                    self.assertFalse(service.flush_done.is_set())
                    self.assertEqual(
                        (await http.post("/router/flush")).status_code, 409
                    )
                    self.assertFalse(pending.done() or service.leases)
                    self.assertEqual(service.engine.cached_prefix([1, 2, 3]), 2)
                finally:
                    resume.set()
                lease = await pending
                self.assertEqual(lease.cached_tokens_estimated, 0)
                lease.release()
            self.assertTrue(service.flush_done.is_set())

    async def test_a_grant_can_expire_before_the_client_reads_it(self) -> None:
        service = await self.start(idle=0.06)
        async with LeaseClient(self.path) as client, asyncio.timeout(2):
            transport = client.writer.transport
            transport.pause_reading()
            pending = asyncio.create_task(client.acquire(ids=[1]))
            try:
                await until(lambda: bool(service.leases))
                await until(lambda: not service.leases)
            finally:
                transport.resume_reading()
            self.assertEqual(
                await pending, AcquireError(1, 408, "lease expired before use")
            )
            self.assertFalse(client._leases)
            valid = await client.acquire(ids=[2])
            valid.release()

    async def test_a_revocation_can_overtake_the_waiter_for_a_grant(self) -> None:
        service = await self.start(idle=0)
        async with LeaseClient(self.path) as client:
            reply = leases._Connection._reply

            def revoke(connection, frame):
                if isinstance(frame, Admitted):
                    connection.writer.write(
                        encode(frame) + encode(Revoked(frame.lease_id))
                    )
                else:
                    reply(connection, frame)

            with mock.patch.object(leases._Connection, "_reply", revoke):
                self.assertEqual(
                    await client.acquire(ids=[1]),
                    AcquireError(1, 408, "lease expired before use"),
                )
            await until(lambda: not service.leases)
            self.assertFalse(service.engine.aborts)
            lease = await client.acquire(ids=[2])
            self.assertEqual(lease.expires_mono_ns, 0)
            self.assertFalse(lease.expired)
            entry = service.leases[lease.request_id]
            self.assertEqual(entry.deadline_ns, 0)
            entry.owner._reply(Revoked(lease.lease_id))
            await until(lambda: lease.expired)
            with self.assertRaisesRegex(ConnectionError, "lease expired"):
                lease.sent()
            lease.release()

    async def test_acquire_checks_the_deadline_even_without_a_revocation(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            reply = leases._Connection._reply

            def late(connection, frame):
                if isinstance(frame, Admitted):
                    frame = msgspec.structs.replace(
                        frame, expires_mono_ns=time.monotonic_ns()
                    )
                reply(connection, frame)

            with (
                mock.patch.object(leases._Connection, "_reply", late),
                mock.patch.object(service.engine, "abort") as abort,
            ):
                self.assertEqual(
                    await client.acquire(ids=[1]),
                    AcquireError(1, 408, "lease expired before use"),
                )
                await until(lambda: not service.leases)
                abort.assert_not_called()
            self.assertFalse(service.engine.rids or client._leases)

    async def test_each_report_renews_the_deadline_and_sent_checks_it_before_use(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            entry = service.leases[lease.request_id]
            self.assertEqual(lease.expires_mono_ns, entry.deadline_ns)
            self.assertGreater(entry.deadline_ns, time.monotonic_ns())
            for report in (
                lease.sent,
                lease.first_token,
                lambda: lease.progress(2),
                lease.heartbeat,
            ):
                before = entry.deadline_ns
                client.writer.transport.pause_reading()
                try:
                    report()
                    await until(lambda before=before: entry.deadline_ns > before)
                    self.assertEqual(lease.expires_mono_ns, before)
                finally:
                    client.writer.transport.resume_reading()
                await until(lambda before=before: lease.expires_mono_ns > before)
                self.assertEqual(lease.expires_mono_ns, entry.deadline_ns)
            lease.complete(2)
            delayed = await client.acquire(ids=[2])
            with mock.patch.object(leases, "time") as clock:
                clock.monotonic_ns.return_value = delayed.expires_mono_ns
                self.assertTrue(delayed.expired)
                with self.assertRaisesRegex(ConnectionError, "lease expired"):
                    delayed.sent()
            delayed.release()
        record = next(
            r for r in service.telemetry.records if r.request_id == delayed.request_id
        )
        self.assertEqual(record.sent_ms, math.inf)

    async def test_a_batch_renews_only_active_owned_leases_at_one_deadline(
        self,
    ) -> None:
        service = await self.start()
        reader, writer = await self.wire()
        keys = []
        for seq in (1, 2):
            writer.write(encode(Acquire(seq, ids=[seq])))
            keys.append(leases.REPLIES.decode(await read_payload(reader)).lease_id)
        for batch in (
            Heartbeat([*keys, "missing", keys[0]]),
            Progress([(keys[0], 2), ("missing", 1), (keys[1], 1)]),
        ):
            writer.write(encode(batch) + encode(Acquire(3, ids=[])))
            renewed = leases.REPLIES.decode(await read_payload(reader))
            self.assertEqual(renewed, Renewed(keys, service.leases["r1"].deadline_ns))
            self.assertEqual(renewed.expires_mono_ns, service.leases["r2"].deadline_ns)
            self.assertIsInstance(
                leases.REPLIES.decode(await read_payload(reader)), AcquireError
            )

    async def test_the_send_guard_applies_only_before_starting_a_request(self) -> None:
        await self.start()
        async with LeaseClient(self.path) as client:
            ready = await client.acquire(ids=[1])
            running = await client.acquire(ids=[2])
            running.sent()
            with mock.patch.object(leases, "time") as clock:
                clock.monotonic_ns.return_value = ready.expires_mono_ns - 50_000_001
                self.assertFalse(ready.expired)
                clock.monotonic_ns.return_value += 1
                self.assertTrue(ready.expired)
                with self.assertRaisesRegex(ConnectionError, "expired"):
                    ready.sent()
                clock.monotonic_ns.return_value = running.expires_mono_ns - 1
                self.assertFalse(running.expired)
                clock.monotonic_ns.return_value += 1
                self.assertTrue(running.expired)
            ready.release()
            running.complete(1)

    async def test_the_watchdog_tells_the_owner_which_lease_expired(self) -> None:
        service = await self.start(idle=0.05)
        reader, writer = await self.wire()
        writer.write(encode(Acquire(1, ids=[1])))
        grant = leases.REPLIES.decode(await read_payload(reader))
        revoked = leases.REPLIES.decode(await asyncio.wait_for(read_payload(reader), 2))
        self.assertGreaterEqual(time.monotonic_ns(), grant.expires_mono_ns)
        self.assertEqual(revoked, Revoked(grant.lease_id, "idle_timeout"))
        self.assertFalse(service.leases)

    async def test_a_record_failure_cannot_strand_the_rest_of_a_boundary(self) -> None:
        service = service_for()
        service.lease_socket = self.path
        service.step_window_ms = 50
        async with (
            asyncio.timeout(3),
            serving(service) as http,
            LeaseClient(self.path) as client,
        ):
            first = await client.acquire(ids=[1])
            second = await client.acquire(ids=[2])
            with (
                mock.patch.object(
                    service.telemetry, "write", side_effect=[OSError("full"), None]
                ) as write,
                self.assertLogs("nimbus", "ERROR") as logs,
            ):
                first.complete(1)
                second.complete(1)
                await until(lambda: not service.leases)
            self.assertIn("could not write telemetry for r1", logs.output[0])
            self.assertEqual(
                [c.args[0].request_id for c in write.call_args_list], ["r1", "r2"]
            )
            self.assertFalse(service.leases or service.driver.requests)
            with mock.patch.object(service.engine, "flush", return_value=True):
                self.assertEqual((await http.post("/router/flush")).status_code, 200)

    async def test_an_idle_record_failure_still_revokes_both_leases(self) -> None:
        service = await self.start(idle=0.06)
        async with LeaseClient(self.path) as client:
            with (
                mock.patch.object(
                    service.telemetry, "write", side_effect=[OSError("full"), None]
                ) as write,
                self.assertLogs("nimbus", level="ERROR") as logs,
            ):
                await asyncio.gather(client.acquire(ids=[1]), client.acquire(ids=[2]))
                await until(lambda: not client._leases)
                self.assertEqual(write.call_count, 2)
            self.assertIn("could not write telemetry for r1", logs.output[0])
            self.assertFalse(service.lease_server.watchdog.done())
            self.assertFalse(
                service.leases or service.driver.requests or service.engine.rids
            )

    async def test_a_disconnect_record_failure_still_reclaims_the_other_lease(
        self,
    ) -> None:
        service = await self.start()
        with (
            mock.patch.object(
                service.telemetry, "write", side_effect=[OSError("full"), None]
            ) as write,
            self.assertLogs("nimbus", level="ERROR") as logs,
        ):
            async with LeaseClient(self.path) as client:
                await asyncio.gather(client.acquire(ids=[1]), client.acquire(ids=[2]))
            await until(lambda: not service.lease_server.connections)
            self.assertEqual(write.call_count, 2)
        self.assertIn("could not write telemetry for r1", logs.output[0])
        self.assertFalse(
            service.leases or service.driver.requests or service.engine.rids
        )

    async def test_the_estimate_is_the_one_at_dispatch_even_if_a_page_then_goes(
        self,
    ) -> None:
        service = await self.start()
        engine = service.engine
        store_prefix(engine)
        acquire = engine.acquire

        async def evict(*args, **kwargs):
            engine.apply([{"type": "BlockRemoved", "block_hashes": [11]}])
            return await acquire(*args, **kwargs)

        async with LeaseClient(self.path) as client:
            with mock.patch.object(engine, "acquire", evict):
                lease = await client.acquire(prompt_tokens=5, prefix_ids=[1, 2])
            self.assertEqual(engine.cached_prefix([1, 2], 5), 1)
            self.assertEqual(
                (lease.decision, lease.cached_tokens_estimated), ("admitted", 2)
            )
            lease.complete(1)
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertEqual(record.cached_tokens_estimated, 2)

    async def test_a_boundary_cannot_move_the_first_token_past_the_end(self) -> None:
        service = await self.start()
        service.step_window_ms = 60
        async with LeaseClient(self.path) as client:
            first, second, third = await asyncio.gather(
                *(client.acquire(ids=[i]) for i in range(3))
            )
            first.first_token(2)
            first.release()
            second.first_token()
            second.complete(1)
            third.progress(4)
            third.release("failed")
        await until(lambda: not service.leases)
        records = {r.request_id: r for r in service.telemetry.records}
        for lease, count, decision in (
            (first, 2, "cancelled"),
            (second, 1, "admitted"),
            (third, 4, "failed"),
        ):
            record = records[lease.request_id]
            self.assertEqual(record.decision, decision)
            self.assertEqual(
                (len(record.token_ms), record.output_tokens), (count, count)
            )
            self.assertEqual(record.first_token_ms, record.token_ms[0])
            self.assertLessEqual(record.token_ms[-1], record.completion_ms)
            self.assertFalse(record.ttft_miss or record.tpot_miss)
            self.assertEqual(record.tpot_overrun_ms, 0)

    async def test_a_late_first_report_plans_at_receipt_with_the_callers_pace(
        self,
    ) -> None:
        service = await self.start(service_for("certified_commit"))
        service.step_window_ms = 10
        driver = service.driver
        policy = driver.router.policy
        # Observe what the policy knew during the decision itself.
        plans = []
        decide = policy.on_event

        def plan(event, snapshot):
            plans.append(policy.planner.planning_state(snapshot))
            return decide(event, snapshot)

        async with LeaseClient(self.path) as client:
            for count in (1, 3):
                lease = await client.acquire(ids=[1])
                entry = service.leases[lease.request_id]
                plans.clear()
                first_ns = time.monotonic_ns()
                await asyncio.sleep(0.037)
                before = service.now_ms()
                with mock.patch.object(policy, "on_event", plan):
                    entry.advance(count, last_ns=first_ns)
                first = entry.token_ms[0]
                self.assertGreaterEqual(driver.router.now_ms, before)
                self.assertEqual(driver.router.gpu_free_ms, driver.router.now_ms)
                self.assertEqual(
                    plans, [(driver.router.now_ms, [(lease.request_id, count, first)])]
                )
                self.assertIsNone(driver.delivery.next_wake_ms())
                lease.progress(count + 1)
                state = driver.requests[lease.request_id]
                await until(
                    lambda state=state, total=count + 1: state.generated == total
                )
                self.assertEqual(state.first_token_ms, first)
                lease.complete()
                await until(lambda: not service.leases)

    async def test_a_batched_first_token_sets_the_pace_for_later_plans(self) -> None:
        service = await self.start(service_for("certified_commit"))
        service.step_window_ms = 30
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            entry = service.leases[lease.request_id]
            state = service.driver.requests[lease.request_id]
            entry.advance(2)
            self.assertEqual(state.status, "dispatched")
            await until(lambda: state.status == "resident")
            self.assertEqual(state.first_token_ms, entry.token_ms[0])
            self.assertLess(state.first_token_ms, service.driver.router.boundary_ms)
            lease.complete()

    async def test_a_delayed_batch_keeps_the_callers_times_and_pace(self) -> None:
        service = service_for()
        service.profile = replace(PROFILE, slo=replace(PROFILE.slo, tpot_ms=2))
        await self.start(service)
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            key = lease.lease_id
            start = time.monotonic_ns()
            await asyncio.sleep(0.04)
            for frame in (
                Sent(key, start),
                FirstToken(key, 1, start + 2_000_000),
                Progress([(key, 4)], [(start + 6_000_000, start + 26_000_000)]),
                Complete(key, 4, 1, start + 28_000_000),
            ):
                client.writer.write(encode(frame))
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertAlmostEqual(record.sent_ms, start / 1_000_000, delta=1)
        for at, offset in zip(record.token_ms, (2, 6, 16, 26), strict=True):
            self.assertAlmostEqual(at - record.sent_ms, offset, delta=1)
        self.assertAlmostEqual(record.completion_ms - record.sent_ms, 28, delta=1)
        self.assertFalse(record.ttft_miss)
        self.assertTrue(record.tpot_miss)
        self.assertAlmostEqual(record.tpot_overrun_ms, 18, delta=1)

    async def test_terminal_frames_date_pending_tokens_before_the_end(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            done, cancelled, tail = await asyncio.gather(
                *(client.acquire(ids=[i]) for i in range(3))
            )
            with paused_writer(client.writer) as (resume, size, _):
                start = time.monotonic_ns()
                with mock.patch.object(leases, "time") as clock:
                    clock.monotonic_ns.return_value = start
                    for lease in (done, cancelled, tail):
                        lease.first_token()
                    clock.monotonic_ns.return_value = start + 3_000_000
                    for lease in (done, cancelled, tail):
                        lease.progress(2)
                    clock.monotonic_ns.return_value = start + 9_000_000
                    tail.progress(4)
                await asyncio.sleep(0.13)
                with mock.patch.object(leases, "time") as clock:
                    clock.monotonic_ns.return_value = start + 123_000_000
                    done.complete(2, 1)
                    cancelled.release()
                    tail.complete(5)
                size.return_value = 0
                resume.set()
                await until(lambda: not service.leases)
        records = {r.request_id: r for r in service.telemetry.records}
        for lease in (done, cancelled, tail):
            record = records[lease.request_id]
            offsets = (0, 3, 6, 9, 123) if lease is tail else (0, 3)
            for stamp, offset in zip(record.token_ms, offsets, strict=True):
                self.assertAlmostEqual(stamp - record.first_token_ms, offset, delta=1)
            self.assertAlmostEqual(
                record.completion_ms - record.first_token_ms, 123, delta=1
            )
            self.assertFalse(record.tpot_miss)
        self.assertEqual(records[done.request_id].cached_tokens_reported, 1)

    async def test_out_of_order_and_future_clocks_keep_the_events_in_order(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            key = lease.lease_id
            now = time.monotonic_ns()
            for frame in (
                Sent(key, 1),
                FirstToken(key, 1, now),
                Progress([(key, 3)], [(now - 1, 2)]),
                Progress([(key, 4)], [(2**64 - 1, 2**64 - 1)]),
                Release(key, "failed", False, 5, first_mono_ns=now, at_mono_ns=1),
            ):
                client.writer.write(encode(frame))
        (record,) = service.telemetry.records
        self.assertEqual(record.sent_ms, record.dispatch_ms)
        times = [record.sent_ms, *record.token_ms, record.completion_ms]
        self.assertEqual(len(times), 7)
        self.assertEqual(times, sorted(times))
        self.assertLessEqual(record.completion_ms, service.now_ms())

    async def test_an_impossible_final_count_is_bounded_and_still_ends_the_lease(
        self,
    ) -> None:
        service = service_for()
        service.profile = replace(PROFILE, context_tokens=32, model_context_tokens=32)
        await self.start(service, idle=0)
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            key = lease.lease_id
            for frame in (
                FirstToken(key, 2**64 - 1),
                Progress([(key, 2**64 - 1)]),
                Complete(key, -1),
                Complete(key, 2, -1),
            ):
                client.writer.write(encode(frame))
            self.assertIsInstance(await client.acquire(ids=[]), AcquireError)
            self.assertEqual(service.leases[lease.request_id].token_ms, [])
            with self.assertLogs("nimbus", level="WARNING"):
                lease.complete(2**64 - 1)
                await until(lambda: not service.leases)
            self.assertFalse(service.driver.requests or service.engine.rids)
        (record,) = service.telemetry.records
        self.assertEqual((record.output_tokens, len(record.token_ms)), (32, 32))

    async def test_bad_frames_reclaim_the_owners_leases(self) -> None:
        service = await self.start()
        for data in (
            b"\0\0",
            leases.LENGTH.pack(4) + b"x",
            leases.LENGTH.pack(1) + b"\xc1",
        ):
            reader, writer = await self.wire()
            writer.write(encode(Acquire(1, ids=[1])))
            await read_payload(reader)
            writer.write(data)
            writer.write_eof()
            self.assertEqual(await asyncio.wait_for(reader.read(), 1), b"")
            self.assertFalse(service.leases)
        self.assertEqual(len(service.telemetry.records), 3)

    async def test_a_corrupt_reply_fails_pending_acquires_and_closes_the_connection(
        self,
    ) -> None:
        service = await self.start(service_for("lazy"))
        async with LeaseClient(self.path) as client:
            first = await client.acquire(ids=[1])
            pending = asyncio.create_task(
                client.acquire(ids=[2], remote_ttft_ms=math.inf)
            )
            await until(lambda: len(service.leases) == 2)
            writer = service.leases[first.request_id].owner.writer
            writer.write(leases.LENGTH.pack(1) + b"\xc1")
            with self.assertRaisesRegex(ConnectionError, "lease connection lost"):
                await asyncio.wait_for(pending, 1)
            self.assertTrue(first.expired)
            self.assertTrue(client.writer.is_closing())
        await until(lambda: not service.leases)

    async def test_one_drain_holds_only_each_streams_latest_count_and_heartbeat(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            first, second, third = await asyncio.gather(
                *(client.acquire(ids=[i]) for i in range(3))
            )
            writer = client.writer
            with (
                paused_writer(writer) as (resume, size, drain),
                mock.patch.object(writer, "write", wraps=writer.write) as write,
            ):
                first.sent()
                second.first_token()
                start = service.now_ms()
                for count in range(2, 12):
                    for lease in (first, second, third):
                        lease.progress(count)
                        lease.heartbeat()
                    await asyncio.sleep(0.001)
                end = service.now_ms()
                second.complete()
                third.release("failed")
                drain.assert_awaited_once()
                self.assertEqual(write.call_count, 1)
                self.assertEqual(len(client._outbox), 3)
                size.return_value = 0
                resume.set()
                await until(lambda: client._drain_task is None)
                frames = [
                    leases.EVENTS.decode(call.args[0][4:])
                    for call in write.call_args_list
                ]
                self.assertEqual(
                    [type(frame) for frame in frames],
                    [Sent, Heartbeat, Progress, FirstToken, Complete, Release],
                )
                progress = frames[2]
                self.assertEqual(progress.items, [(first.lease_id, 11)])
                (span,) = progress.spans
                self.assertLess(span[0], span[1])
                self.assertEqual(frames[1], Heartbeat([first.lease_id]))
            first.complete()
        await until(lambda: not service.leases)
        records = {r.request_id: r for r in service.telemetry.records}
        self.assertEqual([len(r.token_ms) for r in records.values()], [11, 11, 11])
        times = records[first.request_id].token_ms
        self.assertAlmostEqual(times[0], span[0] / 1_000_000, delta=1)
        self.assertAlmostEqual(times[-1], span[1] / 1_000_000, delta=1)
        self.assertLessEqual(start - 1, times[0])
        self.assertLessEqual(times[-1], end + 1)

    async def test_close_drains_discrete_events_counts_and_heartbeats_before_eof(
        self,
    ) -> None:
        service = await self.start()
        client = await LeaseClient.connect(self.path)
        first, second = await asyncio.gather(
            client.acquire(ids=[1]), client.acquire(ids=[2])
        )
        writer = client.writer
        with (
            paused_writer(writer) as (resume, size, drain),
            mock.patch.object(writer, "write", wraps=writer.write) as write,
        ):
            first.sent()
            first.progress(9)
            first.heartbeat()
            second.complete(3)
            closing = asyncio.create_task(client.close())
            await asyncio.sleep(0)
            self.assertFalse(closing.done())
            size.return_value = 0
            resume.set()
            await asyncio.wait_for(closing, 1)
            self.assertEqual(drain.await_count, 2)
            tags = [
                msgspec.msgpack.decode(call.args[0][4:])[0]
                for call in write.call_args_list
            ]
            self.assertEqual(tags, ["sent", "heartbeat", "progress", "complete"])
        await until(lambda: not service.leases)
        self.assertCountEqual(
            [(r.decision, r.output_tokens) for r in service.telemetry.records],
            [("admitted", 3), ("cancelled", 9)],
        )

    async def test_progress_can_pass_other_streams_but_preserves_its_own_first_token(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            first, second = await asyncio.gather(
                client.acquire(ids=[1]), client.acquire(ids=[2])
            )
            with (
                paused_writer(client.writer) as (resume, size, _),
                mock.patch.object(
                    client.writer, "write", wraps=client.writer.write
                ) as write,
            ):
                first.sent()
                second.sent()
                second.first_token()
                await asyncio.sleep(0.01)
                first.progress(1)
                second.progress(2)
                size.return_value = 0
                resume.set()
                await until(lambda: client._drain_task is None)
                frames = [
                    leases.EVENTS.decode(c.args[0][4:]) for c in write.call_args_list
                ]
                self.assertEqual(
                    [type(f) for f in frames],
                    [Sent, Progress, Sent, FirstToken, Progress],
                )
                self.assertEqual(frames[1].items, [(first.lease_id, 1)])
                self.assertEqual(frames[-1].items, [(second.lease_id, 2)])
            first.complete()
            second.complete()
        await until(lambda: not service.leases)
        record = next(
            r for r in service.telemetry.records if r.request_id == second.request_id
        )
        self.assertGreater(record.token_ms[1] - record.token_ms[0], 5)

    async def test_close_in_the_same_turn_as_progress_keeps_the_tokens(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            lease.progress(7)
        (record,) = service.telemetry.records
        self.assertEqual(
            (record.decision, record.output_tokens, len(record.token_ms)),
            ("cancelled", 7, 7),
        )

    async def test_close_times_out_waiting_for_a_peer_that_never_reads_eof(
        self,
    ) -> None:
        service = await self.start()
        client = await LeaseClient.connect(self.path)
        lease = await client.acquire(ids=[1])
        peer = service.leases[lease.request_id].owner.writer.transport
        peer.pause_reading()
        try:
            pending = asyncio.create_task(client.acquire(ids=[2]))
            await until(lambda: bool(client._pending))
            await asyncio.wait_for(client.close(timeout=0.04), 1)
            with self.assertRaises(ConnectionError):
                await asyncio.wait_for(pending, 1)
            await client.close()
            self.assertTrue(lease.expired)
            self.assertTrue(client.writer.is_closing() and client._reader.done())
        finally:
            peer.resume_reading()
        await until(lambda: not service.leases)

    async def test_close_times_out_while_the_outbox_is_still_blocked(self) -> None:
        service = await self.start()
        client = await LeaseClient.connect(self.path)
        lease = await client.acquire(ids=[1])
        with paused_writer(client.writer):
            lease.sent()
            lease.complete(2)
            await asyncio.wait_for(client.close(timeout=0.04), 1)
        self.assertFalse(client._drain_task or client._outbox)
        self.assertTrue(client._reader.done())
        await until(lambda: not service.leases)

    async def test_large_acquires_share_a_drain_without_losing_sibling_streams(
        self,
    ) -> None:
        service = await self.start()
        payload = "x" * (5 * 1024 * 1024)
        async with LeaseClient(self.path) as client, asyncio.timeout(3):
            sibling = await client.acquire(ids=[1])
            with paused_writer(client.writer) as (resume, _, _):
                sibling.sent()
                first = asyncio.create_task(
                    client.acquire(ids=[2], caller_request_id=payload)
                )
                await asyncio.sleep(0)
                self.assertGreater(client._acquire_bytes, leases.MAX_WRITE_BUFFER_BYTES)
                cancelled = asyncio.create_task(client.acquire(ids=[3]))
                second = asyncio.create_task(
                    client.acquire(ids=[4], caller_request_id=payload)
                )
                await asyncio.sleep(0)
                self.assertFalse(second.done())
                cancelled.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await cancelled
                self.assertFalse(client.writer.is_closing())
                self.assertEqual(len(client._outbox), 1)
            resume.set()
            for lease in await asyncio.gather(first, second):
                self.assertIsInstance(lease, ClientLease)
                lease.complete(1)
            sibling.complete(2)
            await until(lambda: not service.leases)
        self.assertEqual(
            sorted(r.output_tokens for r in service.telemetry.records), [1, 1, 2]
        )

    async def test_a_large_acquire_reserves_room_for_reports_and_cancellation(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client, asyncio.timeout(3):
            first = await client.acquire(ids=[1])
            second = await client.acquire(ids=[2])
            with (
                paused_writer(client.writer) as (resume, _, _),
                mock.patch.object(leases, "MAX_OUTBOX_FRAMES", 1),
            ):
                first.sent()
                pending = asyncio.create_task(
                    client.acquire(ids=[3], caller_request_id="x" * (5 * 1024 * 1024))
                )
                await until(lambda: bool(client._outbox))
                first.first_token()
                second.sent()
                first.complete(1)
                second.release()
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                self.assertFalse(client.writer.is_closing())
                self.assertEqual(
                    leases.EVENTS.decode(client._outbox[-1][0][4:]), CancelAcquire(3)
                )
            resume.set()
            sibling = await client.acquire(ids=[4])
            sibling.release()
            await until(lambda: not service.leases)
            self.assertEqual(
                (client._acquire_bytes, client._control_bytes, client._control_frames),
                (0, 0, 0),
            )
            records = {r.request_id: r for r in service.telemetry.records}
            self.assertEqual(records[first.request_id].output_tokens, 1)
            self.assertEqual(records[second.request_id].decision, "cancelled")

    async def test_the_outbox_frame_limit_rejects_only_the_new_acquire(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            first = await client.acquire(ids=[1])
            with (
                mock.patch.object(
                    client.writer.transport,
                    "get_write_buffer_size",
                    return_value=leases.WRITE_HIGH + 1,
                ),
                mock.patch.object(leases, "MAX_OUTBOX_FRAMES", 1),
            ):
                first.sent()
                first.first_token()
                self.assertEqual(
                    await client.acquire(ids=[2]),
                    AcquireError(2, 429, "lease outbox full"),
                )
                self.assertFalse(client.writer.is_closing())
            second = await client.acquire(ids=[3])
            second.release()
            first.complete()
            await until(lambda: not service.leases)
        self.assertEqual(service.driver.completed, 1)

    async def test_an_outbox_that_cannot_drain_gives_up_the_connection(self) -> None:
        service = await self.start()
        for limit in ("MAX_CONTROL_FRAMES", "MAX_CONTROL_BYTES"):
            with self.subTest(limit=limit):
                async with LeaseClient(self.path) as client:
                    lease = await client.acquire(ids=[1])
                    with mock.patch.object(
                        client.writer.transport,
                        "get_write_buffer_size",
                        return_value=leases.WRITE_HIGH + 1,
                    ):
                        lease.sent()
                        lease.first_token()
                        with (
                            mock.patch.object(leases, limit, 1),
                            self.assertRaisesRegex(ConnectionError, "outbox full"),
                        ):
                            lease.complete()
                    self.assertTrue(client.writer.is_closing())
                await until(lambda: not service.leases)
                self.assertFalse(client._outbox)
                self.assertFalse(client._drain_task)

    async def test_the_pending_limit_applies_only_to_acquires_still_waiting(
        self,
    ) -> None:
        service = await self.start(service_for("lazy"))
        async with LeaseClient(self.path) as client:
            first = await client.acquire(ids=[1])
            with mock.patch.object(leases, "MAX_PENDING_ACQUIRES", 1):
                pending = asyncio.create_task(
                    client.acquire(ids=[2], remote_ttft_ms=math.inf)
                )
                await until(lambda: len(service.leases) == 2)
                self.assertEqual(
                    await client.acquire(ids=[3]),
                    AcquireError(3, 429, "too many pending acquires"),
                )
                first.complete(1)
                second = await asyncio.wait_for(pending, 1)
                second.release()
                await until(lambda: not service.leases)
                third = await client.acquire(ids=[3])
                third.release()

    async def test_a_slow_reader_gets_one_drain_and_a_bound_on_all_replies(
        self,
    ) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            writer = service.leases[lease.request_id].owner.writer
            with paused_writer(writer) as (resume, size, drain):
                await asyncio.gather(client.acquire(ids=[2]), client.acquire(ids=[3]))
                self.assertEqual((await client.acquire(ids=[True])).code, 400)
                drain.assert_awaited_once()
                size.return_value = leases.MAX_WRITE_BUFFER_BYTES
                try:
                    with self.assertRaises(ConnectionError):
                        await asyncio.wait_for(client.acquire(ids=[4]), 1)
                finally:
                    resume.set()
        await until(lambda: not service.leases)
        self.assertFalse(service.engine.rids)
        self.assertEqual(
            [r.decision for r in service.telemetry.records], ["cancelled"] * 4
        )

    async def test_a_late_first_token_does_not_bypass_an_overdue_cutoff(self) -> None:
        def spin_until(loop: asyncio.AbstractEventLoop, target_s: float) -> None:
            while loop.time() < target_s:
                time.sleep(0.001)

        async def check(
            index: int, policy: str, frame_cls: type, want_decision: str
        ) -> None:
            sock_path = self.path.with_name(f"late-{index}.sock")
            service = service_for(policy)
            service.step_window_ms = 10.0
            service.lease_socket = sock_path
            await service.start()
            try:
                async with LeaseClient(sock_path) as client:
                    first = await client.acquire(ids=[1] * 100)
                    waiting = asyncio.create_task(
                        client.acquire(ids=[2] * 100, remote_ttft_ms=440.0)
                    )
                    await until(lambda: "r2" in service.driver.requests)
                    # Stall one loop turn just past r2's cutoff so the overdue
                    # timer and r1's late FirstToken compete on the real UDS wire.
                    cutoff_s = service.driver.requests["r2"].cutoff_ms / 1_000.0
                    first_ns = time.monotonic_ns()
                    client.writer.write(encode(FirstToken(first.lease_id, 1, first_ns)))
                    spin_until(service.loop, cutoff_s + 0.002)
                    await until(
                        lambda: service.leases[first.request_id].reported_tokens == 1
                    )
                    first.complete(1)
                    second = await asyncio.wait_for(waiting, 1)
                    self.assertIsInstance(second, frame_cls)
                    self.assertEqual(second.decision, want_decision)
                    if isinstance(second, ClientLease):
                        second.complete(1)
                await until(lambda: not service.leases)
            finally:
                await service.stop()

        expected = {
            "lazy": (DeclinedFrame, "declined_at_cutoff"),
            "certified_commit": (ClientLease, "committed"),
        }
        for index, (policy, (frame_cls, want_decision)) in enumerate(expected.items()):
            with self.subTest(policy=policy):
                await check(index, policy, frame_cls, want_decision)

    async def test_flush_times_out_and_shutdown_clears_blocked_admissions(
        self,
    ) -> None:
        service = service_for()
        service.flush_timeout_s = 0.05
        service.lease_socket = self.path
        started, hung = asyncio.Event(), asyncio.Event()

        async def slow_flush(path: str) -> httpx.Response:
            self.assertEqual(path, "/flush_cache")
            started.set()
            await hung.wait()
            return httpx.Response(200)

        async with serving(service) as http, LeaseClient(self.path) as client:
            store_prefix(service.engine)
            with mock.patch.object(service.local.http, "post", slow_flush):
                flush_resp = await asyncio.wait_for(http.post("/router/flush"), 1)
                self.assertEqual(flush_resp.status_code, 504)
                self.assertFalse(flush_resp.json()["flushed"])
                self.assertEqual(service.engine.cached_prefix([1, 2, 3]), 0)
                lease = await asyncio.wait_for(client.acquire(ids=[1]), 1)
                lease.release()
                await until(lambda: not service.leases)

                # Now start another hung flush and shut down while HTTP & Lease wait.
                started.clear()
                service.flush_timeout_s = 30.0
                flush_task = asyncio.create_task(http.post("/router/flush"))
                await started.wait()
                http_req = asyncio.create_task(
                    http.post(
                        "/v1/completions",
                        json={"prompt": [1, 2], "max_tokens": 1, "stream": True},
                    )
                )
                lease_req = asyncio.create_task(client.acquire(ids=[3]))
                await asyncio.sleep(0.01)
                await asyncio.wait_for(service.stop(), 1)
                self.assertEqual((await flush_task).status_code, 503)
                self.assertEqual((await http_req).status_code, 503)
                with self.assertRaises((ConnectionError, asyncio.CancelledError)):
                    res = await lease_req
                    if isinstance(res, AcquireError) and res.code == 503:
                        raise ConnectionError(res.message)
                self.assertFalse(
                    service.live
                    or service.leases
                    or service.driver.requests
                    or service.engine.claims
                )

        # Sub-case: upstream flush recovers while stop() is already underway.
        sock2 = self.path.with_name("recover.sock")
        svc2 = service_for()
        svc2.lease_socket = sock2
        started2, recover2 = asyncio.Event(), asyncio.Event()

        async def recovering_flush(path: str) -> httpx.Response:
            started2.set()
            try:
                await recover2.wait()
            except asyncio.CancelledError:
                pass
            return httpx.Response(200)

        async with serving(svc2) as http2, LeaseClient(sock2) as client2:
            with mock.patch.object(svc2.local.http, "post", recovering_flush):
                ft2 = asyncio.create_task(http2.post("/router/flush"))
                await started2.wait()
                hr2 = asyncio.create_task(
                    http2.post(
                        "/v1/completions",
                        json={"prompt": [1, 2], "max_tokens": 1, "stream": True},
                    )
                )
                lr2 = asyncio.create_task(client2.acquire(ids=[3]))
                await asyncio.sleep(0.01)
                svc2.stopping = True
                recover2.set()
                await asyncio.sleep(0)
                await asyncio.wait_for(svc2.stop(), 1)
                await asyncio.gather(ft2, hr2, lr2, return_exceptions=True)
                self.assertFalse(
                    svc2.live
                    or svc2.leases
                    or svc2.driver.requests
                    or svc2.engine.claims
                )

    async def test_hybrid_http_stream_records_new_states_after_a_completed_lease(
        self,
    ) -> None:
        service = service_for()
        service.lease_socket = self.path
        engine = service.engine
        engine.recurrent_model({"max_mamba_cache_size": 3})

        async def fake_stream(path, body, headers, sent=None):
            if sent is not None:
                sent(service.now_ms())
            yield leases_chunk(b'{"choices":[{"text":"hi"}]}')
            # SGLang publishes the run's state before the stream closes.
            engine.apply([run(20, None, (20, 21))])
            yield leases_chunk(
                b'{"choices":[{"text":"","finish_reason":"stop"}],'
                b'"usage":{"prompt_tokens":2,"completion_tokens":1}}'
            )

        def leases_chunk(raw: bytes):
            from llm_nimbus.server.upstream import parse_event

            return parse_event(raw, service.now_ms())

        async with serving(service) as http, LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[10, 11])
            lease.first_token()
            await until(lambda: service.leases[lease.request_id].reported_tokens == 1)
            engine.apply([stored(10, None, (10,))])
            lease.complete(1)
            await until(lambda: not service.leases)
            self.assertEqual(engine.cached_prefix([10, 11]), 1)

            with mock.patch.object(service.local, "stream", fake_stream):
                resp = await http.post(
                    "/v1/completions",
                    json={"prompt": [20, 21, 22], "max_tokens": 1, "stream": True},
                )
                self.assertEqual(resp.status_code, 200)
            await until(lambda: not service.live)
            self.assertEqual(engine.cached_prefix([20, 21, 99]), 2)

    async def test_llama_cpp_flush_timeout_clears_slot_mirror_before_probing(
        self,
    ) -> None:
        from llm_nimbus.server import engines as server_engines
        from llm_nimbus.server.service import create_app
        from tests.server.test_server import complete, llama_service

        service, _ = llama_service("eager", slots=2)
        service.flush_timeout_s = 0.05
        prompt = list(range(1, 42))
        real_probe = server_engines.probe_request
        hung = asyncio.Event()

        async def partial_probe(client, index, ids):
            if index == 0:
                return await real_probe(client, index, ids)
            await hung.wait()
            return 0, 0

        await service.start()
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(service)),
                base_url="http://router",
            ) as http:
                await complete(http, prompt)
                await until(lambda: not service.live)
                self.assertEqual(service.engine.cached_prefix(prompt), 40)

                with mock.patch.object(server_engines, "probe_request", partial_probe):
                    flush_resp = await asyncio.wait_for(http.post("/router/flush"), 1)
                self.assertEqual(flush_resp.status_code, 504)
                self.assertEqual(service.engine.cached_prefix(prompt), 0)
        finally:
            await service.stop()

    async def test_eof_during_hello_raises_connection_error(self) -> None:
        eof_path = self.path.parent / "eof.sock"
        eof_path.parent.mkdir(parents=True, exist_ok=True)
        server = await asyncio.start_unix_server(
            lambda _r, writer: writer.close(), path=str(eof_path)
        )
        async with server:
            with self.assertRaises(ConnectionError):
                await LeaseClient.connect(eof_path)

    async def test_queued_lease_and_http_refresh_recurrent_lru_in_dispatch_order(
        self,
    ) -> None:
        from llm_nimbus.server.service import create_app

        service = service_for("lazy")
        service.lease_socket = self.path
        engine = service.engine
        engine.recurrent_model({"max_mamba_cache_size": 2})

        app = create_app(service)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://router"
            ) as http,
            LeaseClient(self.path) as client,
        ):
            engine.apply([run(10, None, (10, 11)), run(20, None, (20, 21))])
            # While blocker prefills (in_flight), lazy holds waiting requests.
            blocker = await client.acquire(ids=[99], max_tokens=1)
            queued_lease = asyncio.create_task(
                client.acquire(ids=[10, 11, 12], max_tokens=1)
            )
            await until(lambda: len(service.leases) == 2)
            queued_http = asyncio.create_task(
                http.post(
                    "/v1/completions",
                    json={"prompt": [20, 21, 22], "max_tokens": 1, "stream": True},
                )
            )
            await until(lambda: len(service.live) == 1)

            # blocker's first token dispatches [lease A, HTTP B] in one batch.
            blocker.first_token()
            admitted = await queued_lease
            resp = await queued_http
            self.assertEqual(resp.status_code, 200)
            blocker.complete(1)
            admitted.complete(1)
            await until(lambda: not service.leases and not service.live)

        # Lease A ([10, 11]) dispatched first, HTTP B ([20, 21]) second, so storing
        # C ([30, 31]) evicts [10, 11] and keeps [20, 21].
        engine.apply([run(30, None, (30, 31))])
        self.assertEqual(engine.cached_prefix([10, 11, 99]), 0)
        self.assertEqual(engine.cached_prefix([20, 21, 99]), 2)

    async def test_complete_respects_authoritative_engine_output_count_below_progress(
        self,
    ) -> None:
        for policy in ("lazy", "certified_commit"):
            with self.subTest(policy=policy):
                service = service_for(policy)
                service.lease_socket = self.path.parent / f"{policy}.sock"
                await service.start()
                try:
                    async with LeaseClient(service.lease_socket) as client:
                        lease = await client.acquire(ids=[1, 2, 3])
                        lease.first_token(1)
                        lease.progress(2)
                        lease.complete(1, cached_tokens_reported=0)
                    await until(lambda svc=service: not svc.leases)
                finally:
                    await service.stop()
                (record,) = service.telemetry.records
                self.assertEqual(record.output_tokens, 1)
                self.assertEqual(len(record.token_ms), 2)

    async def test_client_lease_context_heartbeats_observes_and_releases_on_exit(
        self,
    ) -> None:
        service = await self.start(idle=0.08)
        with mock.patch.object(
            service.engine.upstream, "post", new_callable=mock.AsyncMock
        ) as abort:
            async with LeaseClient(self.path) as client:
                self.assertTrue(client.is_open)
                # 1. Quiet prefill past idle timeout stays open via context heartbeats.
                first = await client.acquire(ids=[1])
                async with first:
                    await asyncio.sleep(0.14)
                    self.assertTrue(first.is_open)
                    self.assertEqual(first.observe(0), 0)
                    self.assertEqual(first.observe(1), 1)
                    self.assertEqual(first.observe(2), 3)
                    with self.assertRaises(ValueError):
                        first.observe(-1)
                    first.complete(3)
                self.assertFalse(first.is_open)

                # 2. Early exit without complete() cancels and aborts.
                second = await client.acquire(ids=[2])
                async with second:
                    second.observe(1)
                await until(lambda: abort.await_count == 1)
                abort.assert_awaited_with("/abort_request", second.engine_fields)

                # 3. Exception inside context settles as failed and aborts.
                third = await client.acquire(ids=[3])
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    async with third:
                        third.observe(1)
                        raise RuntimeError("boom")
                await until(lambda: abort.await_count == 2)

                # 4. Revoked lease raises ConnectionError on observe().
                fourth = await client.acquire(ids=[4])
                await asyncio.sleep(0.14)
                await until(lambda: not fourth.is_open)
                with self.assertRaises(ConnectionError):
                    fourth.observe(0)

            self.assertFalse(client.is_open)
        await until(lambda: len(service.telemetry.records) == 4)
        by_id = {
            r.request_id: (r.decision, r.output_tokens)
            for r in service.telemetry.records
        }
        self.assertEqual(by_id[first.request_id], ("admitted", 3))
        self.assertEqual(by_id[second.request_id], ("cancelled", 1))
        self.assertEqual(by_id[third.request_id], ("failed", 1))
        self.assertEqual(by_id[fourth.request_id], ("cancelled", 0))

    async def test_short_idle_timeout_renews_across_quiet_prefill(self) -> None:
        service = await self.start(idle=0.01)
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            async with lease:
                await asyncio.sleep(0.1)
                self.assertTrue(lease.is_open)
                lease.observe(1)
                lease.complete(1)
        await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertEqual((record.decision, record.output_tokens), ("admitted", 1))

    async def test_decline_budget_includes_telemetry_write(self) -> None:
        service = await self.start(declining_service())
        now = service.now_ms

        def clock():
            return now() + (60 if service.telemetry.records else 0)

        async with LeaseClient(self.path) as client:
            with mock.patch.object(service, "now_ms", clock):
                decline = await client.acquire(
                    ids=[1], elapsed_ms=PROFILE.slo.ttft_fixed_ms - 35
                )
        self.assertIsInstance(decline, DeclinedFrame)
        self.assertGreater(decline.deadline_mono_ns, 0)
        self.assertLess(decline.ttft_left_ms, -15)

    async def test_observe_checks_expiry_once_and_validates_the_total(self) -> None:
        await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            lease.sent()
            with self.assertRaises(ValueError):
                lease.observe(2**64)
            end = lease.expires_mono_ns
            with mock.patch.object(leases, "time") as clock:
                clock.monotonic_ns.side_effect = [end - 1, end + 1, end + 2]
                self.assertEqual(lease.observe(1), 1)
                with self.assertRaisesRegex(ConnectionError, "lease expired"):
                    lease.observe(1)
            with self.assertRaises(ValueError):
                lease.observe(2**64 - 1)
            lease.complete(1)

    async def test_revoked_and_settled_leases_stop_reporting(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            revoked = await client.acquire(ids=[1])
            service.leases[revoked.request_id].expire()
            await until(lambda: not revoked.is_open)
            settled = await client.acquire(ids=[2])
            settled.observe(2)
            settled.complete(2)
            with mock.patch.object(client, "_send") as send:
                for lease in (revoked, settled):
                    lease.first_token(3)
                    lease.progress(4)
                    lease.complete(4)
                    lease.release()
                send.assert_not_called()
            self.assertEqual((revoked._total, settled._total), (0, 2))
        settled.complete(2)
        settled.release()

    async def test_complete_while_renewal_is_in_flight(self) -> None:
        service = await self.start()
        async with LeaseClient(self.path) as client:
            lease = await client.acquire(ids=[1])
            entry = service.leases[lease.request_id]
            old = lease.expires_mono_ns
            client.writer.transport.pause_reading()
            try:
                lease.first_token(1)
                await until(lambda: entry.deadline_ns > old)
                with mock.patch.object(leases, "time") as clock:
                    clock.monotonic_ns.return_value = old
                    self.assertTrue(lease.expired)
                    lease.complete(2)
            finally:
                client.writer.transport.resume_reading()
            await until(lambda: not service.leases)
        (record,) = service.telemetry.records
        self.assertEqual((record.decision, record.output_tokens), ("admitted", 2))

    async def test_stop_cleans_up_after_connection_failure(self) -> None:
        service = await self.start()
        server = service.lease_server
        run = leases._Connection.run

        async def fail_on_close(connection, reader):
            await run(connection, reader)
            raise RuntimeError("unexpected connection failure")

        with mock.patch.object(leases._Connection, "run", fail_on_close):
            async with LeaseClient(self.path):
                with self.assertLogs("nimbus", level="ERROR") as logs:
                    await service.stop()
        self.assertIn("lease connection task failed", logs.output[0])
        self.assertTrue(server.watchdog.done())
        self.assertFalse(self.path.exists())
