"""Manager contract, concurrent gateway updates and worker lifetime fences."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp import web

from llm_nimbus import SLO, Profile, Provider, StepModel
from llm_nimbus.manager import contract, daemon
from llm_nimbus.manager.client import (
    ManagedBypass,
    ManagerClient,
    ManagerError,
    lease_connection,
)

PROFILE = Profile(
    name="org/model",
    workload="chat",
    step=StepModel(1, 0.0001, 0, 1, 0.01, 0),
    slo=SLO(1000, 0, 0, 100),
    provider=Provider(100, 0, 25, 0, 0),
    context_tokens=4096,
    kv_capacity_tokens=65536,
).to_json()


ENGINE = "http://sglang:30000"
SPEC = {"base_profile_json": PROFILE, "engine_url": ENGINE}
EMPTY = {"waiting": 0, "in_flight": 0, "residents": 0, "leases": 0}


def document(revision, **changes):
    return {"epoch": "0", "revision": revision, "instances": {"gpu": SPEC | changes}}


class ManagerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Leave room for the instance name on systems with short AF_UNIX paths.
        folder = self.enterContext(tempfile.TemporaryDirectory(dir="."))
        self.root = Path(os.path.relpath(folder))
        self.enterContext(patch.dict(os.environ, NIMBUS_RUNTIME_DIR=str(self.root)))

    def test_profile_overrides_and_addresses(self):
        spec = contract.validate_instance(
            "gpu",
            SPEC
            | {
                "engine_url": ENGINE + "/v1/",
                "kv_events_endpoint": "tcp://[::1]:5557",
                "slo_override": {"tpot_ms": 50, "ttft_threshold_tokens": 32},
            },
        )
        self.assertEqual(spec["engine_url"], ENGINE)
        self.assertEqual(spec["base_profile_json"], PROFILE)
        self.assertEqual(contract.effective_profile(spec).slo, SLO(1000, 0, 32, 50))
        doc = document(1)
        doc["instances"]["second"] = SPEC | {"engine_url": "https://SGLANG:30000/v1"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            contract.validate_document(doc)

    def test_launch_uses_the_validated_profile_without_changing_the_snapshot(self):
        doc = document(1, enabled=True, slo_override={"tpot_ms": 50})
        with patch.object(Profile, "from_json", wraps=Profile.from_json) as read:
            snapshot, launches = contract.parse_document(doc)
        read.assert_called_once_with(PROFILE)
        launch = launches["gpu"]
        self.assertEqual(launch.profile.slo.tpot_ms, 50)
        self.assertEqual(launch.kv, "tcp://sglang:5557")
        self.assertEqual(snapshot["instances"]["gpu"]["base_profile_json"], PROFILE)
        self.assertIsNone(snapshot["instances"]["gpu"]["kv_events_endpoint"])
        self.assertEqual(contract.parse_document(snapshot), (snapshot, launches))
        self.assertEqual(contract.parse_document(document(2))[1], {})

    def test_only_enabled_engines_reserve_the_effective_publisher(self):
        for first, second in [
            (None, None),
            (None, "tcp://SGLANG.:05557/"),
            (None, "tcp://0.0.0.0:5557"),
            (None, "tcp://[::]:5557"),
            ("tcp://tunnel:6000", "tcp://TUNNEL:6000"),
            ("tcp://[::1]:6000", "tcp://[0:0::1]:6000"),
        ]:
            with self.subTest(first=first, second=second):
                doc = document(1, enabled=True, kv_events_endpoint=first)
                spec = SPEC | {
                    "engine_url": "http://sglang:30001",
                    "kv_events_endpoint": second,
                }
                doc["instances"]["b"] = spec
                before = contract.validate_update(doc)
                spec["enabled"] = True
                with self.assertRaisesRegex(ValueError, "Duplicate Nimbus KV events"):
                    contract.validate_update(doc, previous=before)
                spec["kv_events_endpoint"] = "tcp://sglang:5558"
                contract.validate_update(doc, previous=before)

    def test_legacy_conflicts_can_shrink_but_cannot_gain_an_owner(self):
        doc = document(1, enabled=True)
        for port in (30001, 30002):
            doc["instances"][str(port)] = SPEC | {
                "engine_url": f"http://sglang:{port}",
                "enabled": True,
            }
        before = contract.validate_document(doc)
        doc["instances"]["gpu"]["enabled"] = False
        partial = contract.validate_update(doc, previous=before)
        doc["instances"]["gpu"]["enabled"] = True
        doc["instances"]["30001"]["enabled"] = False
        with self.assertRaisesRegex(ValueError, "Duplicate Nimbus KV events"):
            contract.validate_update(doc, previous=partial)

    async def test_conflicts_survive_restore_without_starting_ambiguous_subscribers(
        self,
    ):
        doc = document(7, enabled=True)
        doc["instances"]["b"] = SPEC | {
            "engine_url": "http://sglang:30001",
            "enabled": True,
        }
        doc["instances"]["other"] = SPEC | {
            "engine_url": "http://other:30000",
            "enabled": True,
        }
        manager = daemon.Manager(self.root)
        manager.snapshot.write_text(json.dumps(doc))
        # Hold healthy launches at process creation so we can inspect ownership.
        starts = asyncio.Queue()

        async def spawn(child, launch, token):
            starts.put_nowait(child.directory.name)
            await asyncio.Future()

        self.enterContext(patch.object(daemon._Instance, "_spawn", spawn))
        async with asyncio.timeout(3):
            await manager._start(manager.app())
            try:
                self.assertEqual(await starts.get(), "other")
                manager.apply(doc)
                for key in ("gpu", "b"):
                    child = manager.instances[key]
                    await child.task
                    self.assertEqual(child.status()["error_code"], "kv_events_conflict")
                    self.assertEqual(child.bypass.read_text(), "nimbus_disabled")
                self.assertEqual(json.loads(manager.snapshot.read_text()), doc)
                self.assertTrue(starts.empty())
                doc["instances"]["b"]["kv_events_endpoint"] = "tcp://sglang:5558"
                manager.apply(doc | {"revision": 8})
                self.assertEqual({await starts.get(), await starts.get()}, {"gpu", "b"})
                self.assertTrue(starts.empty())
                for child in manager.instances.values():
                    self.assertIsNone(child.status()["error_code"])
            finally:
                for child in manager.instances.values():
                    child.task.cancel()
                await asyncio.gather(
                    *(c.task for c in manager.instances.values()),
                    return_exceptions=True,
                )

    async def test_publisher_handoff_waits_for_previous_generation(self):
        manager = daemon.Manager(self.root)
        old = manager.instances["old"] = daemon._Instance(self.root / "old", manager)
        old.active = contract.parse_document(document(1, enabled=True))[1]["gpu"]
        child = daemon._Instance(self.root / "new", manager)
        child.wanted = contract.parse_document(
            document(2, enabled=True, engine_url="http://sglang:30001")
        )[1]["gpu"]

        async def drained(_):
            self.assertIsNone(child.active)
            old.active = None

        child._wait = AsyncMock(side_effect=drained)
        child._spawn = AsyncMock(side_effect=asyncio.CancelledError)
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(child._run(), 2)
        child._wait.assert_awaited_once()
        child._spawn.assert_awaited_once()

    def test_invalid_spec(self):
        for change in [
            {"policy": "other"},
            {"policy": []},
            {"enabled": 1},
            {"restart_generation": -1},
            {"args": "--shell"},
            {"base_profile_json": "{}"},
            {"base_profile_json": PROFILE.replace("org/model", "/etc/private")},
            {"base_profile_json": PROFILE.replace("65536", "-1")},
            {"slo_override": {"tpot_ms": float("nan")}},
            {"slo_override": {"ttft_threshold_tokens": True}},
            {"slo_override": {"ttft_fixed_ms": 0}},
            {"slo_override": {"output_allowance_tokens": 0}},
            {"slo_override": {"fake": 1}},
            {"engine_url": "http://foo@bar"},
            {"engine_url": "http://host?token=1"},
            {"engine_url": "http://host:1/path"},
            {"kv_events_endpoint": "file:///tmp/private"},
            {"kv_events_endpoint": "tcp://host"},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                contract.validate_document(document(1, **change))

    def test_identifier_and_external_sockets(self):
        self.assertEqual(contract.managed_id(contract.lease_path("a-b_1")), "a-b_1")
        self.assertIsNone(contract.managed_id(str(self.root / "lease.sock")))
        (self.root / "alias").symlink_to(self.root.resolve(), target_is_directory=True)
        self.assertEqual(
            contract.managed_id(str(self.root / "alias" / "gpu" / "lease.sock")), "gpu"
        )
        self.assertIsNone(contract.managed_id("/tmp/external/lease.sock"))
        for key in ("..", "", "../model", "m" * 33, "a/a"):
            with self.assertRaises(ValueError):
                contract.lease_path(key)

    def test_only_unlink_abandoned_unix_sockets(self):
        path = self.root / "lease.sock"
        path.write_text("")
        with self.assertRaises(FileExistsError):
            daemon._cleanup_stale_socket(path)
        path.unlink()
        path.symlink_to("missing")
        with self.assertRaises(FileExistsError):
            daemon._cleanup_stale_socket(path)
        self.assertTrue(path.is_symlink())
        path.unlink()
        with socket.socket(socket.AF_UNIX) as live:
            live.bind(str(path))
            live.listen()
            with self.assertRaises(FileExistsError):
                daemon._cleanup_stale_socket(path)
            self.assertTrue(path.is_socket())
        daemon._cleanup_stale_socket(path)
        self.assertFalse(path.exists())

    async def test_recovery_fences_old_workers_and_never_saves_secrets(self):
        manager = daemon.Manager(self.root)
        manager.apply(document(7), token="hf_secret")
        child = manager.instances["gpu"]
        await child.task
        self.assertEqual(child.state, "stopped")
        self.assertEqual(child.bypass.read_text(), "nimbus_disabled")
        manager.apply(document(6, enabled=True))
        self.assertEqual(manager.document["revision"], 7)
        with self.assertRaises(web.HTTPConflict):
            manager.apply(document(7, enabled=True))
        manager.apply(
            document(1, label="restored") | {"epoch": "10"}, token="hf_secret"
        )
        await manager.instances["gpu"].task
        self.assertNotIn("hf_secret", manager.snapshot.read_text())
        self.assertNotIn("hf_secret", json.dumps(child.status()))
        restored = daemon.Manager(self.root)
        await restored._start(restored.app())
        restored.apply(document(80, enabled=True) | {"epoch": "9"})
        self.assertEqual(restored.document, manager.document)
        self.assertIsNone(restored.instances["gpu"].wanted)
        await restored._shutdown(restored.app())

    async def test_managed_gate_fences_prelease_and_rejects_wrong_engine(self):
        manager = daemon.Manager(self.root)
        manager.apply(document(1))
        child = manager.instances["gpu"]
        await child.task
        lease = contract.lease_path("gpu")
        mock_client = AsyncMock()

        async def enter(url=ENGINE):
            async with lease_connection(
                lease, url + "/v1/chat/completions", connect=mock_client
            ):
                self.fail("must not call the engine")

        with self.assertRaisesRegex(ManagedBypass, "nimbus_disabled"):
            await enter()
        child.bypass.unlink()
        with self.assertRaisesRegex(aiohttp.ClientConnectionError, "unavailable"):
            await enter()
        child.binding.write_text(f"boot-1\n{ENGINE}")
        with self.assertRaisesRegex(aiohttp.ClientConnectionError, "mismatch"):
            await enter("http://other:30000")
        child._probe = AsyncMock(return_value=EMPTY)
        # This worker already entered, but the server has not recorded a lease.
        pooled = AsyncMock()
        pooled.return_value.hello.boot_id = "boot-1"
        async with lease_connection(lease, ENGINE, connect=pooled) as client:
            self.assertIs(client, pooled.return_value)
            child.bypass.write_text("nimbus_draining")
            with self.assertRaisesRegex(ManagedBypass, "nimbus_draining"):
                await enter()
            self.assertFalse(await child._idle())
        pooled.return_value.__aexit__.assert_not_awaited()
        self.assertTrue(await child._idle())
        child._probe.return_value = None
        self.assertFalse(await child._idle())
        child._probe.return_value = EMPTY | {"residents": 2}
        self.assertFalse(await child._idle())
        self.assertEqual(child.draining, 2)
        mock_client.assert_not_called()
        child.bypass.unlink()
        mock_client.return_value.hello.boot_id = "boot-2"
        with self.assertRaisesRegex(aiohttp.ClientConnectionError, "process changed"):
            await enter()
        mock_client.return_value.acquire.assert_not_awaited()

    async def test_sdk_closes_its_own_connection_on_stream_failure(self):
        path = str(self.root / "lease.sock")
        with patch("llm_nimbus.manager.client.LeaseClient") as lease:
            connection = lease.return_value
            with self.assertRaisesRegex(OSError, "stream ended"):
                async with lease_connection(path, ENGINE) as client:
                    self.assertIs(client, connection.__aenter__.return_value)
                    raise OSError("stream ended")
            connection.__aexit__.assert_awaited_once()

    async def test_cancelled_connect_releases_gate(self):
        path = contract.lease_path("gpu")
        manager = daemon.Manager(self.root)
        manager.apply(document(1))
        child = manager.instances["gpu"]
        await child.task
        child._probe = AsyncMock(return_value=EMPTY)
        child.binding.write_text(f"boot\n{ENGINE}")
        child.bypass.unlink()
        connecting = asyncio.Event()

        async def connect(path):
            connecting.set()
            await asyncio.Future()

        async def request():
            async with lease_connection(path, ENGINE, connect=connect):
                self.fail("unexpected admission")

        async with asyncio.timeout(2):
            task = asyncio.create_task(request())
            await connecting.wait()
            self.assertFalse(await child._idle())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(await child._idle())

    async def test_child_logs_drain_oversized_lines_and_redact_the_next_error(self):
        child = daemon._Instance(self.root / "gpu", daemon.Manager(self.root))
        child.state = "starting"
        stderr = asyncio.StreamReader(limit=2**20)
        with self.assertLogs(daemon.__name__, "INFO") as captured:
            logs = asyncio.create_task(
                child._logs(SimpleNamespace(stderr=stderr), "hf_secret")
            )
            # The child may fill the pipe several times before the first newline.
            stderr.feed_data(b"x" * (2**20 + 1) + b"hf_")
            await asyncio.sleep(0)
            stderr.feed_data(b"secret tail\nready \xff\nConnectError hf_secret")
            stderr.feed_eof()
            await asyncio.wait_for(logs, 2)
        self.assertTrue(stderr.at_eof())
        self.assertNotIn("secret", "\n".join(captured.output))
        messages = [r.getMessage() for r in captured.records]
        self.assertIn("[gpu] ready \ufffd", messages)
        self.assertIn("[gpu] ConnectError [redacted]", messages)
        self.assertEqual(child.error, "engine_unreachable")

    async def test_child_logs_skip_only_successful_load_polls(self):
        child = daemon._Instance(self.root / "gpu", daemon.Manager(self.root))
        stderr = asyncio.StreamReader()
        stderr.feed_data(
            b'2026-01-01 00:00:00,000 httpx HTTP Request: GET http://sglang/v1/loads "HTTP/1.1 200 OK"\n'
            b'httpx HTTP Request: GET http://sglang/v1/loads "HTTP/1.1 503 Service Unavailable"\n'
            b'httpx HTTP Request: GET http://sglang/server_info "HTTP/1.1 200 OK"\n'
        )
        stderr.feed_eof()
        with self.assertLogs(daemon.__name__, "INFO") as captured:
            await child._logs(SimpleNamespace(stderr=stderr), None)
        output = "\n".join([r.getMessage() for r in captured.records])
        self.assertNotIn('/v1/loads "HTTP/1.1 200 OK"', output)
        self.assertIn('/v1/loads "HTTP/1.1 503 Service Unavailable"', output)
        self.assertIn('/server_info "HTTP/1.1 200 OK"', output)

    async def test_running_child_is_idempotent_and_force_does_not_replay(self):
        manager = daemon.Manager(self.root)
        boots = asyncio.Queue()

        class Process:
            pid = 42
            returncode = None

            def __init__(self):
                self.exit = asyncio.Event()
                self.stderr = asyncio.StreamReader()
                self.stderr.feed_eof()

            async def wait(self):
                await self.exit.wait()
                return self.returncode

            def terminate(self):
                self.returncode = 0
                self.exit.set()

        async def spawn(*args, **kwargs):
            self.assertIn("--kv-events-endpoint=tcp://sglang:5557", args)
            self.assertNotIn("hf_secret", args)
            self.assertEqual(kwargs["env"]["HF_TOKEN"], "hf_secret")
            process = Process()
            boots.put_nowait(process)
            return process

        async def probe(self, *, startup=False):
            return EMPTY | {"leases": 1}

        self.enterContext(patch.object(asyncio, "create_subprocess_exec", spawn))
        self.enterContext(patch.object(daemon._Instance, "_probe", probe))
        async with asyncio.timeout(5):
            initial = document(1, enabled=True)
            manager.apply(initial, token="hf_secret")
            proc = await boots.get()
            child = manager.instances["gpu"]
            self.assertEqual(child.state, "running")
            manager.apply(initial, token="hf_secret")
            manager.apply(document(2, enabled=True, label="rename"), token="hf_secret")
            self.assertEqual(child.state, "running")
            self.assertFalse(child.changed.is_set())
            update = document(3, enabled=True, restart_generation=1)
            manager.apply(update, token="hf_secret")
            while not child.draining:
                await asyncio.sleep(0)
            self.assertEqual(child.state, "draining")
            self.assertFalse(proc.exit.is_set())
            manager.apply(update, force_id="gpu", token="hf_secret")
            self.assertFalse(child.force)
            manager.apply(update, force_id="gpu", force_pid=99, token="hf_secret")
            self.assertFalse(child.force)
            manager.apply(update, force_id="gpu", force_pid=42, token="hf_secret")
            await boots.get()
            self.assertTrue(proc.exit.is_set())
            self.assertEqual(child.status()["restart_count"], 1)
            manager.apply(update, force_id="gpu", token="hf_secret")
            self.assertFalse(child.changed.is_set())
            manager.apply(document(4), force_id="gpu", force_pid=42)
            await child.task
            self.assertEqual(child.state, "stopped")
            manager.apply(document(5) | {"instances": {}})
            await child.task
            self.assertFalse(manager.instances)

    async def test_reconcile_recovers_if_publishing_a_gate_failed(self):
        manager = daemon.Manager(self.root)
        doc = document(1)
        with (
            patch.object(
                daemon._Instance,
                "configure",
                side_effect=OSError("cannot publish gate"),
            ),
            self.assertRaisesRegex(OSError, "publish"),
        ):
            manager.apply(doc)
        self.assertFalse(manager.applied)
        manager.apply(doc)
        self.assertTrue(manager.applied)
        child = manager.instances["gpu"]
        await child.task
        self.assertEqual(child.bypass.read_text(), "nimbus_disabled")

    async def test_failed_start_cannot_admit_using_previous_engine(self):
        manager = daemon.Manager(self.root)
        directory = self.root / "gpu"
        directory.mkdir()
        old = directory / "binding"
        old.write_text(ENGINE)
        path = directory / "lease.sock"
        path.write_text("owned by another process")
        manager.apply(document(1, enabled=True, engine_url="http://new"))
        child = manager.instances["gpu"]
        async with asyncio.timeout(2):
            while child.state != "backoff":
                await asyncio.sleep(0)
            self.assertEqual(child.error, "socket_in_use")
            self.assertTrue(path.is_file())
            self.assertFalse(old.exists())
            self.assertFalse(child.bypass.exists())
            with self.assertRaisesRegex(aiohttp.ClientConnectionError, "unavailable"):
                async with lease_connection(str(path), ENGINE, connect=AsyncMock()):
                    self.fail("unexpected gate admission")
            await manager._shutdown(manager.app())

    async def test_real_control_socket_preserves_epoch_and_does_not_leak_secrets(self):
        manager = daemon.Manager(self.root)
        client = ManagerClient()
        runner = web.AppRunner(manager.app())
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.UnixSite(runner, str(client.socket)).start()
        self.assertEqual((await client.state())["revision"], 0)
        updated = await client.reconcile(document(5), token="hf_secret")
        self.assertEqual(updated["revision"], 5)
        self.assertEqual(manager.token, "hf_secret")
        self.assertEqual((await client.reconcile(document(4)))["revision"], 5)
        with self.assertRaises(ManagerError) as error:
            await client.reconcile(document(5, label="new"), token="hf_other")
        self.assertEqual(error.exception.status, 409)
        self.assertNotIn("hf_other", repr(error.exception))
        self.assertNotIn("hf_", manager.snapshot.read_text())
        self.assertEqual(
            (await client.reconcile(document(1) | {"epoch": "12"}))["revision"], 1
        )
