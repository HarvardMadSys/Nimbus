"""The HTTP example only forwards requests that Nimbus explicitly declines."""

import json
import unittest

import httpx

from examples.server import chat
from llm_nimbus.server.service import create_app
from tests.server.fixtures import CHAT_PATH, mock_client, service_for


class ServerExample(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.forwarded = []

        def provider(request):
            self.forwarded.append(json.loads(request.content))
            return httpx.Response(200, content=b"data: remote\n\n")

        self.provider = await self.enterAsyncContext(
            mock_client("http://provider/v1", {CHAT_PATH: provider})
        )

    async def stream(self, policy):
        service = service_for(policy)
        await service.start()
        self.addAsyncCleanup(service.stop)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(service)),
            base_url="http://nimbus/v1",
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

    async def test_unrelated_conflicts_do_not_trigger_offload(self):
        for body in (b'{"error":{"type":"other"}}', b"Conflict"):
            with self.subTest(body=body):

                def conflict(request, body=body):
                    return httpx.Response(409, content=body)

                async with mock_client(
                    "http://nimbus/v1", {CHAT_PATH: conflict}
                ) as client:
                    with self.assertRaises(httpx.HTTPStatusError):
                        await anext(chat(client, self.provider, "test-model", "Hi"))
        self.assertEqual(self.forwarded, [])
