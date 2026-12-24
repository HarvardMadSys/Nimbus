"""Compute aggregate metrics from a private run, or check the published aggregates."""

import argparse
import csv
import json
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "src/experiment.json").read_text(), parse_float=D)
SLO = CFG["slo"]
PROVIDER = CFG["provider"]


def cost(inputs, outputs):
    return (
        int(inputs) * PROVIDER["input_usd_per_token"]
        + int(outputs) * PROVIDER["output_usd_per_token"]
    )


def miss(r):
    return (
        not r["ok"]
        or r["ttft_ms"] > SLO["ttft_fixed_ms"]
        or (r.get("tpot_ms") or 0) > SLO["tpot_ms"]
    )


def percentile(data, p):
    data = sorted(v for v in data if v is not None)
    if not data:
        return None
    lo, rest = divmod((len(data) - 1) * p, 100)
    return round(
        data[lo] + (data[min(lo + 1, len(data) - 1)] - data[lo]) * rest / 100, 5
    )


def read(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or len({r["i"] for r in rows}) != len(rows):
        raise ValueError("Missing rows or duplicate turn IDs")
    return sorted(rows, key=lambda r: r["i"])


def summarize(rows):
    ok = [r for r in rows if r["ok"]]
    cloud = [r for r in ok if r["route"] == "cloud"]
    local = [r for r in ok if r["route"] == "local"]
    hosts = [r for r in local if (r.get("tiers") or {}).get("host", 0) > 0]
    measured = [
        r for r in local if r.get("mirror") is not None and r.get("cached") is not None
    ]
    runs = {}
    cont = []
    for r in cloud:
        n = runs.get(r["predecessor"], 0)
        runs[r["i"]] = 1 + n
        if n:
            cont.append(r)

    def billing(rs):
        ins = sum(r["prompt"] for r in rs)
        outs = sum(r["out"] for r in rs)
        return ins, outs, str(cost(ins, outs))

    ci, co, usd = billing(cloud)
    ri, ro, rusd = billing(cont)
    return {
        "observed": len(rows),
        "errors": len(rows) - len(ok),
        "ttft_misses": sum(r["ttft_ms"] > SLO["ttft_fixed_ms"] for r in ok),
        "tpot_misses": sum((r.get("tpot_ms") or 0) > SLO["tpot_ms"] for r in ok),
        "miss_or_error": sum(map(miss, rows)),
        "cloud": len(cloud),
        "cloud_input": ci,
        "cloud_output": co,
        "mock_usd": usd,
        **{
            f"{k}_p{p}_ms": percentile([r.get(k + "_ms") for r in ok], p)
            for k in ["ttft", "tpot"]
            for p in (50, 95, 99)
        },
        "host_hit_requests": len(hosts),
        "host_hit_tokens": sum(r["tiers"]["host"] for r in hosts),
        "host_hits_with_zero_total_estimate": sum(r.get("mirror") == 0 for r in hosts)
        if measured
        else None,
        "local_measured": len(measured),
        "absolute_error_tokens": sum(abs(r["mirror"] - r["cached"]) for r in measured),
        "starts": len(cloud) - len(cont),
        "continuations": len(cont),
        "longest": max(runs.values(), default=0),
        "continuation_input": ri,
        "continuation_output": ro,
        "continuation_usd": rusd,
    }


def pairs(a, b):
    left = {r["i"]: r for r in a}
    right = {r["i"]: r for r in b}
    keys = left.keys() & right.keys()
    fields = (
        "session",
        "at_ms",
        "predecessor",
        "think_ms",
        "prompt",
        "output",
        "reused",
    )
    if not keys or any(left[i][k] != right[i][k] for i in keys for k in fields):
        raise ValueError("Incompatible workloads")
    shared = [
        i
        for i in keys
        if all(
            table[i]["ok"]
            and table[i]["route"] == "local"
            and table[i].get("cached") is not None
            and table[i].get("mirror") is not None
            for table in (left, right)
        )
    ]
    cloud_local = [
        right[i]
        for i in keys
        if left[i].get("route") == "cloud"
        and right[i].get("route") == "local"
        and not miss(right[i])
    ]
    return {
        "overlap": len(keys),
        "miss_or_error_on_overlap": [
            sum(miss(t[i]) for i in keys) for t in (left, right)
        ],
        "paired_local": len(shared),
        "paired_absolute_error_tokens": [
            sum(abs(t[i]["cached"] - t[i]["mirror"]) for i in shared)
            for t in (left, right)
        ],
        "right_local_met_after_left_cloud": len(cloud_local),
        "with_host_hit": sum(
            (r.get("tiers") or {}).get("host", 0) > 0 for r in cloud_local
        ),
        **{
            x + "_" + y: sum(
                left[i].get("route") == x and right[i].get("route") == y for i in keys
            )
            for x in ("local", "cloud")
            for y in ("local", "cloud")
        },
    }


def host_matches(rows, path, reference=None):
    arrivals = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        i = int(record["caller"].removeprefix("ab-"))
        if i in arrivals:
            raise ValueError("Duplicate arrival")
        arrivals[i] = record
    if set(arrivals) != {r["i"] for r in rows}:
        raise ValueError("Arrival IDs differ from request IDs")
    truth = {
        r["i"]: r
        for r in rows
        if r["ok"]
        and r["route"] == "local"
        and (r.get("tiers") is not None or r.get("cached") == 0)
    }
    predicted = {i for i in truth if arrivals[i]["host"] > 0}
    actual = {i for i, r in truth.items() if (r.get("tiers") or {}).get("host", 0) > 0}
    hits = predicted & actual
    result = {
        "observed_local": len(truth),
        "predicted": len(predicted),
        "true_positive": len(hits),
        "actual": len(actual),
    }
    if reference is not None:
        result["true_positive_on_cloud_local"] = sum(
            r["i"] in hits and r.get("route") == "cloud" for r in reference
        )
    return result


def check():
    def table(name):
        with (ROOT / f"results/{name}.csv").open() as f:
            return {r["arm"]: r for r in csv.DictReader(f)}

    summary = table("summary")
    cache = table("cache_accuracy")
    seq = table("offload_sequences")
    pair = json.loads((ROOT / "results/pairs.json").read_text())["EF"]
    assert set(summary) == set(cache) == set("ABCDEF") and set(seq) == set("CDEF")
    for g, r in summary.items():
        assert (r["observed"] == r["planned"]) == (g != "A")
        assert (
            int(r["errors"]) + max(int(r["ttft_misses"]), int(r["tpot_misses"]))
            <= int(r["miss_or_error"])
            <= sum(int(r[k]) for k in ("errors", "ttft_misses", "tpot_misses"))
        )
        assert cost(r["cloud_input"], r["cloud_output"]) == D(r["mock_usd"])
        if g in seq:
            s = seq[g]
            assert int(s["starts"]) + int(s["continuations"]) == int(r["cloud"])
            assert cost(s["continuation_input"], s["continuation_output"]) == D(
                s["continuation_usd"]
            )
            assert int(r["cloud"]) + int(cache[g]["local_measured"]) == int(
                r["observed"]
            )
    assert pair["local_local"] + pair["cloud_cloud"] + pair["cloud_local"] + pair[
        "local_cloud"
    ] == int(summary["E"]["planned"])
    for g, k in [("E", "cloud_local"), ("F", "local_cloud")]:
        assert pair["cloud_cloud"] + pair[k] == int(summary[g]["cloud"])
        assert pair["local_local"] == int(cache[g]["paired_local"])
        print(
            g,
            "paired MAE",
            int(cache[g]["paired_absolute_error_tokens"]) / pair["local_local"],
        )
    for first, last in ("CD", "DE", "EF"):
        a, b = (D(summary[g]["mock_usd"]) for g in (first, last))
        print(first, last, f"change in mock cost {(b / a - 1):+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument(
        "--arrivals", type=Path, help="Tiered arrival log for the last request log"
    )
    args = parser.parse_args()
    paths = args.logs
    if len(paths) > 2 or (args.arrivals and not paths):
        parser.error("Provide one or two request logs with --arrivals")
    if not paths:
        check()
    else:
        groups = list(map(read, paths))
        for group in groups:
            print(json.dumps(summarize(group), indent=2))
        if len(groups) == 2:
            print(json.dumps(pairs(*groups), indent=2))

        if args.arrivals:
            print(
                json.dumps(
                    host_matches(
                        groups[-1],
                        args.arrivals,
                        groups[0] if len(groups) == 2 else None,
                    ),
                    indent=2,
                )
            )
