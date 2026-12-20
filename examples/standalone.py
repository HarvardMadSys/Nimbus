r"""Stream through Nimbus over HTTP. Run these commands from the repository root.

1. Start SGLang (v0.5.23) on a GPU. The two parsers below are specific to Qwen3.6.
    python -m sglang.launch_server --model-path Qwen/Qwen3.6-35B-A3B-FP8 \
      --host 127.0.0.1 --port 30000 --max-prefill-tokens 262144 --enable-cache-report \
      --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
      --kv-events-config '{"publisher":"zmq","endpoint":"tcp://127.0.0.1:5557","bind":true}'

2. In a second terminal, calibrate the idle engine (flushes caches).
    python -m pip install 'llm-nimbus[server]'
    python -m llm_nimbus.server.calibrate --engine sglang --workload coding \
      --engine-url http://127.0.0.1:30000 --model Qwen/Qwen3.6-35B-A3B-FP8 --profile fit.json

3. Replace the sample SLO and provider timings with your own, then start Nimbus.
    jq '.slo.ttft_fixed_ms=2000 | .provider.ttft_fixed_ms=300 |
        .provider.stream_ms_per_token=10' fit.json > serving.json
    python -m llm_nimbus.server --engine sglang --engine-url http://127.0.0.1:30000 \
      --profile serving.json --listen 127.0.0.1:8000

4. In a third terminal, test streaming without a provider key. Expect a local
   stream (200) or an explicit decline (409). This request stays on your host.
    curl -iN http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"Qwen/Qwen3.6-35B-A3B-FP8","messages":[{"role":"user","content":"Hi"}],"stream":true}'

5. To enable fallback, set PROVIDER_API_KEY only in this terminal and replace
   the provider URL. Both endpoints must serve the same model name.
    python -m examples.standalone --model Qwen/Qwen3.6-35B-A3B-FP8 --provider https://provider.example/v1
"""

import asyncio
import os
import sys
from argparse import ArgumentParser, RawTextHelpFormatter
from collections.abc import AsyncIterator
from uuid import uuid4

import httpx


async def chat(
    nimbus: httpx.AsyncClient, provider: httpx.AsyncClient, model: str, prompt: str
) -> AsyncIterator[bytes]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    headers = {
        "X-Nimbus-Request-Id": uuid4().hex,
        "X-Nimbus-Elapsed-Ms": "0",  # No queueing at this client.
        # A gateway with a live estimate can set X-Nimbus-Remote-TTFT-Ms here.
    }
    path = "chat/completions"
    async with nimbus.stream("POST", path, json=body, headers=headers) as reply:
        if reply.status_code != 409:
            reply.raise_for_status()
            async for chunk in reply.aiter_bytes():
                yield chunk
            return

        # Only an explicit decline permits a second request.
        await reply.aread()
        try:
            declined = reply.json()["error"]["type"] == "nimbus_declined"
        except (ValueError, KeyError, TypeError):
            declined = False
        if not declined:
            reply.raise_for_status()

    async with provider.stream("POST", path, json=body) as reply:
        reply.raise_for_status()
        async for chunk in reply.aiter_bytes():
            yield chunk


async def main() -> None:
    parser = ArgumentParser(description=__doc__, formatter_class=RawTextHelpFormatter)
    parser.add_argument("--nimbus", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="What is a nimbus cloud?")
    args = parser.parse_args()
    key = os.environ.get("PROVIDER_API_KEY")
    if not key:
        parser.error("Set PROVIDER_API_KEY for the remote provider")
    auth = {"Authorization": f"Bearer {key}"}
    async with (
        httpx.AsyncClient(base_url=args.nimbus, timeout=60) as nimbus,
        httpx.AsyncClient(base_url=args.provider, headers=auth, timeout=60) as provider,
    ):
        async for chunk in chat(nimbus, provider, args.model, args.prompt):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    asyncio.run(main())
