"""Check the handoff between the local engine and its upstream caller."""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from examples import engine
from examples.standalone import chat
from llm_nimbus import Nimbus
from llm_nimbus.server.service import create_app
from tests.server.fixtures import CHAT_PATH, mock_client, service_for


class EngineExample(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.nimbus = Nimbus(
            engine.PROFILE, "certified_commit", loop=asyncio.get_running_loop()
        )
        self.addCleanup(self.nimbus.close)

    async def test_local_generation_reports_each_batch(self):
        with patch.object(self.nimbus, "tokens", wraps=self.nimbus.tokens) as tokens:
            status, body = await engine.handle(self.nimbus, "short", [1] * 512)
        self.assertEqual((status, body), (200, {"token_ids": [42, 43, 44]}))
        self.assertEqual(
            [report.args for report in tokens.call_args_list],
            [("short", 2), ("short", 1)],
        )
        self.assertNotIn("short", self.nimbus.requests)

    async def test_decline_precedes_generation(self):
        with patch.object(engine, "generate") as generate:
            status, body = await engine.handle(self.nimbus, "long", [1] * 5000)
        generate.assert_not_called()
        self.assertEqual(status, 409)
        self.assertEqual(body["error"]["type"], "nimbus_declined")
        self.assertEqual(body["nimbus"]["decision"], "declined_over_context")
        self.assertNotIn("long", self.nimbus.requests)


class StandaloneExample(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.forwarded = []

        def provider(request):
            self.assertFalse(any(k.startswith("x-nimbus-") for k in request.headers))
            self.forwarded.append(json.loads(request.content))
            return httpx.Response(200, content=b"data: remote\n\n")

        self.provider = await self.enterAsyncContext(
            mock_client("http://provider/v1", {CHAT_PATH: provider})
        )

    async def stream(self, policy):
        async def check_headers(request):
            self.assertTrue(request.headers["X-Nimbus-Request-Id"])
            self.assertEqual(request.headers["X-Nimbus-Elapsed-Ms"], "0")
            self.assertNotIn("X-Nimbus-Remote-TTFT-Ms", request.headers)

        service = service_for(policy)
        await service.start()
        self.addAsyncCleanup(service.stop)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(service)),
            base_url="http://nimbus/v1",
            event_hooks={"request": [check_headers]},
        ) as client:
            return b"".join(
                [
                    chunk
                    async for chunk in chat(client, self.provider, "test-model", "Hi")
                ]
            )

    async def test_local_stream(self):
        self.assertIn(b"data: [DONE]", await self.stream("fcfs"))
        self.assertEqual(self.forwarded, [])

    async def test_decline_forwards_original_request_once(self):
        self.assertEqual(await self.stream("all_remote"), b"data: remote\n\n")
        self.assertEqual(
            self.forwarded,
            [
                {
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                }
            ],
        )

    async def test_other_errors_do_not_trigger_offload(self):
        for status, body in (
            (400, b'{"detail":"missing provider timing"}'),
            (409, b'{"error":{"type":"other"}}'),
            (409, b'{"error":null}'),
            (409, b"Conflict"),
            (503, b'{"error":{"type":"nimbus_declined"}}'),
        ):
            with self.subTest(status=status, body=body):

                def fail(request, status=status, body=body):
                    return httpx.Response(status, content=body)

                async with mock_client("http://nimbus/v1", {CHAT_PATH: fail}) as client:
                    with self.assertRaises(httpx.HTTPStatusError):
                        await anext(chat(client, self.provider, "test-model", "Hi"))
        self.assertEqual(self.forwarded, [])
