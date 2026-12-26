"""In-process HI gateway (real router, HTTP adapters and managed UDS), no database or external endpoints."""

import asyncio
import contextvars
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import msgspec
import zmq.asyncio
from aiohttp import ClientSession, web
from lanes import ready, url
from routing.routers import FixedRouter
from routing.strategies import build_router
from serving.adapters.base import ModelConfig
from serving.adapters.nimbus_lease import close_nimbus_lease_clients
from serving.adapters.openai_compat import OpenAICompatAdapter
from serving.http import AsyncHTTPClient

from llm_nimbus.manager.client import ManagerClient
from llm_nimbus.manager.contract import lease_path, runtime_dir

C = json.loads(Path("src/experiment.json").read_text())
P = C["provider"]
MODEL = str(Path("glm").resolve())
ID = "glm"
lane = int(os.getenv("LANE", "0"))
assert lane in range(4)
managed = os.getenv("MANAGED", "1") == "1"
ENGINE = url(lane)
KV = "tcp://127.0.0.1:" + str(15557 + lane * 100)
d = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
assert mode in ("smoke", "sample", "formal")
os.environ.update(
    NIMBUS_RUNTIME_DIR=str(d / "run"),
    NIMBUS_TOKENIZER_ROOT=str(Path("glm").resolve()),
    HF_HUB_OFFLINE="1",
)
window = Path("work/window.json").read_bytes()
if mode == "formal" and hashlib.sha256(window).hexdigest() != C["window_sha256"]:
    raise ValueError(
        "Formal runs require the exact private input. Use sample for another workload."
    )
rows = json.loads(window)
current = contextvars.ContextVar("row")
clock = time.monotonic


def write(name, x):
    with (d / name).open("a") as f:
        print(json.dumps(x, separators=(",", ":")), file=f)


def raw(row, s):
    if (
        "cached_tokens_details" in s
        or "prompt_tokens_details" in s
        and "cached" not in row
        or "sglext" in s
    ):
        try:
            x = json.loads(s.removeprefix("data: "))
        except ValueError:
            return
        u = x.get("usage") or {}
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        if hit is not None:
            row["cached"] = hit
        detail = (x.get("sglext") or {}).get("cached_tokens_details") or x.get(
            "cached_tokens_details"
        )
        if detail:
            row["tiers"] = detail


class Measured(OpenAICompatAdapter):
    async def _open_stream_with_pool(self, url, payload, timeout=None, *, grant=None):
        r = current.get()
        local = url.startswith(ENGINE + "/")
        assert local or url.startswith("http://127.0.0.1:")
        assert (grant is not None) == (local and managed)
        r.setdefault("attempts", []).append(["local" if local else "cloud", clock()])
        if local:
            payload["stream_options"] = {
                "include_usage": True,
                "continuous_usage_stats": True,
            }
            r.update(sent=clock())
        if grant is not None:
            r.update(
                admitted=True,
                mirror=grant.cached_tokens_estimated,
                grant_prompt=grant.prompt_tokens,
                decision=grant.decision,
                rid=grant.request_id,
                lease_time=clock(),
            )
        elif not local:
            r.update(mock_start=clock())
        r["route"] = "local" if local else "cloud"
        async for it, le, first, slot in super()._open_stream_with_pool(
            url, payload, timeout, grant=grant
        ):
            r["first_sse"] = clock()
            raw(r, first)

            async def tap(it=it):
                try:
                    async for s in it:
                        raw(r, s)
                        yield s
                finally:
                    await it.aclose()

            yield tap(), le, first, slot


def adapter(url, local):
    name = "local" if local else "cloud"
    return Measured(
        ModelConfig(
            id=MODEL,
            name=MODEL,
            provider=name,
            endpoint_id=name,
            base_url=url,
            deployment_type="self_hosted" if local else "provider_api",
            admission="nimbus" if local and managed else None,
            extra_body={
                "ignore_eos": True,
                "return_cached_tokens_details": True,
                "temperature": 0.0,
            }
            if local
            else {},
            context_length=1048576,
            max_output_length=32768,
            chat_path=None if local else "/cloud",
            include_usage_in_stream=True,
            admission_lease_socket=str(lease_path(ID)) if local and managed else None,
        )
    )


async def mock(req):
    body = await req.json()
    n = body["max_tokens"]
    text = body["messages"][-1]["content"]
    length = lookup[hashlib.sha256(text.encode()).hexdigest()]
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await response.prepare(req)
    first = (
        clock() + (P["ttft_fixed_ms"] + P["ttft_per_input_token_ms"] * length) / 1000
    )
    for k in range(n):
        await asyncio.sleep(
            max(0, first + k * P["stream_ms_per_token"] / 1000 - clock())
        )
        chunk = {
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": " C"},
                    "finish_reason": "length" if k == n - 1 else None,
                }
            ],
        }
        await response.write(b"data: " + msgspec.json.encode(chunk) + b"\n\n")
    usage = {
        "prompt_tokens": length,
        "completion_tokens": n,
        "total_tokens": n + length,
    }
    await response.write(
        b"data: "
        + msgspec.json.encode({"choices": [], "usage": usage})
        + b"\n\ndata: [DONE]\n\n"
    )
    return response


async def observe(client, child, started):
    async with ClientSession() as session:
        while True:
            t = clock()
            if client:
                state = (await client.state())["instances"][ID]
                if state["pid"] != child or state["state"] != "running":
                    raise RuntimeError("Nimbus changed")
                write("state.jsonl", {"t": t, "state": state["router_state"]})
            async with session.get(ENGINE + "/metrics", timeout=20) as resp:
                if resp.status == 200:
                    metrics = [
                        v
                        for v in (await resp.text()).splitlines()
                        if not v.startswith("#")
                        and any(
                            x in v.lower()
                            for x in [
                                "cache",
                                "load_back",
                                "retract",
                                "evict",
                                "prefill",
                                "decode",
                                "running_req",
                                "queued_req",
                                "transfer",
                                "throughput",
                                "num_used_tokens",
                            ]
                        )
                    ]
                    write("metrics.jsonl", {"t": t, "metrics": metrics})
            await asyncio.sleep(5)


async def events():
    s = zmq.asyncio.Context.instance().socket(zmq.SUB)
    s.setsockopt(zmq.SUBSCRIBE, b"")
    s.connect(KV)
    try:
        while True:
            a = await s.recv_multipart()
            t = clock()
            for e in msgspec.msgpack.decode(a[-1])[1]:
                if not isinstance(e, dict):
                    raise TypeError("unexpected event schema")
                write(
                    "kv.jsonl",
                    {
                        "t": t,
                        "seq": int.from_bytes(a[-2], "big") if len(a) >= 3 else None,
                        "kind": e.get("type"),
                        "medium": e.get("medium"),
                        "pages": len(e.get("block_hashes", [])),
                        "tokens": len(e.get("token_ids") or []),
                        "size": e.get("block_size"),
                    },
                )
    finally:
        s.close(0)


async def one(router, x, base, due):
    i = x["i"]
    now = clock()
    r = dict(
        x,
        arrival=now,
        lag_ms=(now - due) * 1e3,
        shift_ms=(now - base) * 1e3 - x["at_ms"],
        previous_done=x["predecessor"] in finished if x["predecessor"] >= 0 else None,
    )
    current.set(r)
    try:
        text = prompts[i]
        usage = {}
        first = last = None
        done = False
        async with asyncio.timeout(900):
            async for s in router.stream_chat_completion(
                MODEL,
                [{"role": "user", "content": text}],
                request_id=f"ab-{i}",
                max_tokens=x["output"],
            ):
                if s.strip() == "data: [DONE]":
                    done = True
                    continue
                a = json.loads(s.removeprefix("data: "))
                if a.get("error"):
                    raise ValueError(str(a["error"])[:140])
                usage.update(a.get("usage") or {})
                route = a.get("_routing") or {}
                if route.get("offload"):
                    r["offload"] = route["offload"]
                for ch in a.get("choices", []):
                    if ch.get("finish_reason") in ("error", "abort"):
                        raise ValueError("finish error")
                    delta = ch.get("delta") or {}
                    if any(
                        delta.get(k)
                        for k in (
                            "content",
                            "reasoning",
                            "reasoning_content",
                            "thinking",
                        )
                    ):
                        last = clock()
                        if first is None:
                            first = last
        count = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        r.update(
            out=count,
            pt=pt,
            done=done,
            ttft_ms=(first - now) * 1e3 if first else None,
            tpot_ms=(last - first) * 1e3 / (count - 1)
            if count and count > 1 and first
            else None,
        )
        if (
            "cached" not in r
            and (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            is not None
        ):
            r["cached"] = usage["prompt_tokens_details"]["cached_tokens"]
        r["ok"] = bool(first and count == x["output"] and pt == x["prompt"] and done)
        if not r["ok"]:
            print("incomplete", i, r, flush=True)
    except Exception as e:  # noqa: BLE001 - record individual turn failures before continuing
        r.update(ok=False, error=type(e).__name__, message=str(e)[:200])
        traceback.print_exc(limit=4)
    finally:
        r["e2e_ms"] = (clock() - now) * 1000
        r["end"] = clock()
        finished.add(i)
        write("requests.jsonl", r)
        if len(finished) % 20 == 0:
            print("completed", len(finished), flush=True)


async def execute(router, duration):
    (d / "ready").touch()
    while not (d / "go").exists() and mode != "smoke":
        await asyncio.sleep(0.05)
    base = clock() if mode == "smoke" else float((d / "go").read_text())
    (d / "start.json").write_text(
        json.dumps(
            {
                "mono": base,
                "epoch": time.time() + base - clock(),
                "duration": duration,
                "mode": mode,
                "managed": managed,
                "lane": lane,
                "model": MODEL,
                "window": hashlib.sha256(window).hexdigest(),
                "n": len(batch),
                "engine": ENGINE,
                "kv": KV,
            }
        )
    )
    signal = {x["i"]: asyncio.Event() for x in batch}

    async def turn(x):
        if x["predecessor"] < 0:
            due = base + x["at_ms"] / 1000
        else:
            await signal[x["predecessor"]].wait()
            due = clock() + x["think_ms"] / 1000
        await asyncio.sleep(max(0, due - clock()))
        await one(router, x, base, due)
        signal[x["i"]].set()

    await asyncio.gather(*(turn(x) for x in batch))
    write("end.jsonl", {"end": clock(), "finished": len(finished)})
    await asyncio.sleep(max(0, base + duration - clock()))
    await asyncio.sleep(2)


async def run_tasks(router, client, child, duration):
    jobs = [
        asyncio.create_task(events()),
        asyncio.create_task(observe(client, child, clock())),
    ]
    try:
        await asyncio.sleep(2)
        run = asyncio.create_task(execute(router, duration))
        jobs.append(run)
        done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        assert run in done
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def main():
    global prompts, lookup, batch, finished
    assert not (d / "requests.jsonl").exists()
    finished = set()
    duration = {
        "sample": max(1, rows[-1]["at_ms"] / 1000 + 1),
        "formal": 3600,
        "smoke": 0,
    }[mode]
    batch = (
        [x for x in rows if x["at_ms"] < duration * 1000]
        if duration
        else [
            dict(
                rows[0],
                i=i,
                at_ms=0,
                output=4,
                predecessor=i - 1,
                think_ms=1200,
                prompt=8192,
            )
            for i in range(2)
        ]
    )
    prompts = {x["i"]: Path("prompts", str(x["i"]) + ".txt").read_text() for x in batch}
    if mode == "smoke":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        demo = " " + " ".join(prompts[0].split()[:8180])
        prompts = {i: demo for i in range(2)}
        for x in batch:
            x["prompt"] = len(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": demo}],
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )
    lookup = {
        hashlib.sha256(prompts[x["i"]].encode()).hexdigest(): x["prompt"] for x in batch
    }
    if mode != "smoke":
        assert ready(lane)
    if not managed:
        fixed = FixedRouter()
        fixed.register_route(MODEL, [(adapter(ENGINE + "/v1", True), 1)])
        try:
            await run_tasks(fixed, None, None, duration)
        finally:
            await AsyncHTTPClient.shared().close()
        print("REPLAY COMPLETE", len(finished))
        return
    prof = json.load((d / "profile.json").open())
    prof.update(name=MODEL, slo=C["slo"], provider=P)
    doc = {
        "epoch": "0",
        "revision": 1,
        "instances": {
            ID: {
                "enabled": True,
                "policy": C["policy"],
                "engine_url": ENGINE,
                "base_profile_json": json.dumps(prof),
                "kv_events_endpoint": KV,
            }
        },
    }
    (d / "manager.json").write_text(json.dumps(doc, indent=2))
    app = web.Application(client_max_size=16 << 20)
    app.router.add_post("/cloud", mock)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    cloud = "http://127.0.0.1:" + str(runner.addresses[0][1])
    daemon = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "llm_nimbus.manager", cwd=str(d)
    )
    try:
        async with asyncio.timeout(45):
            while not (runtime_dir() / "manager.sock").is_socket():
                assert daemon.returncode is None
                await asyncio.sleep(0.1)
        client = ManagerClient()
        await client.reconcile(doc)
        async with asyncio.timeout(200):
            while True:
                st = (await client.state())["instances"][ID]
                if st["state"] == "running" and st.get("router_state"):
                    break
                if st.get("error"):
                    print(st, flush=True)
                await asyncio.sleep(0.5)
        fixed = FixedRouter()
        fixed.register_route(
            MODEL, [(adapter(ENGINE + "/v1", True), 1), (adapter(cloud, False), 1)]
        )
        router = build_router(
            "nimbus",
            {
                "cloud_ttft": {
                    "fixed_ms": P["ttft_fixed_ms"],
                    "per_input_token_ms": P["ttft_per_input_token_ms"],
                }
            },
        )
        router.attach_route_table(fixed, model_scope={MODEL})
        await router.start()
        try:
            await run_tasks(router, client, st["pid"], duration)
        finally:
            await router.stop()
            await close_nimbus_lease_clients()
            await AsyncHTTPClient.shared().close()
    finally:
        if daemon.returncode is None:
            daemon.terminate()
        await daemon.wait()
        await runner.cleanup()
    print("REPLAY COMPLETE", len(finished))


if __name__ == "__main__":
    asyncio.run(main())
