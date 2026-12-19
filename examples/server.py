"""Stream a chat request through a running Nimbus server with HTTPX.

Set PROVIDER_API_KEY and run from the checkout with the two API base URLs.
The server uses the remote latency from its calibrated profile. A decline
sends the same prompt to the provider, which must support the same model.

    python -m examples.server --model MODEL --provider https://provider.example/v1
"""

import argparse
import asyncio
import os
import sys
from collections.abc import AsyncIterator

import httpx


def declined(response: httpx.Response) -> bool:
    try:
        return response.json()["error"]["type"] == "nimbus_declined"
    except (ValueError, KeyError, TypeError):
        return False


async def chat(
    nimbus: httpx.AsyncClient, provider: httpx.AsyncClient, model: str, prompt: str
) -> AsyncIterator[bytes]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }
    async with nimbus.stream("POST", "chat/completions", json=body) as response:
        if response.status_code != 409:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                yield chunk
            return

        # Only an explicit decline, before the first token, permits offload.
        await response.aread()
        if not declined(response):
            response.raise_for_status()

    async with provider.stream("POST", "chat/completions", json=body) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--nimbus", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--provider", required=True, help="Provider API base URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="What is a nimbus cloud?")
    args = parser.parse_args()
    key = os.environ.get("PROVIDER_API_KEY")
    if not key:
        parser.error("Set PROVIDER_API_KEY for the remote provider")
    # Keep credentials on the provider client. Reuse both clients across requests.
    async with (
        httpx.AsyncClient(base_url=args.nimbus, timeout=60) as nimbus,
        httpx.AsyncClient(
            base_url=args.provider,
            headers={"Authorization": f"Bearer {key}"},
            timeout=60,
        ) as provider,
    ):
        async for chunk in chat(nimbus, provider, args.model, args.prompt):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    asyncio.run(main())
