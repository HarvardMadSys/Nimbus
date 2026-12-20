# Scheduling

## Remote cutoff

When the remote route can meet TPOT and has a finite first-token latency,
Nimbus computes the latest time to send the request there.

```text
cutoff_ms = ttft_deadline_ms - remote_ttft_ms - margin_ms
```

where `ttft_deadline_ms` is the TTFT deadline, `remote_ttft_ms` is the expected
first-token latency of the remote route (supplied per request via
`remote_ttft_ms` or taken from the profile's provider line), and `margin_ms` is
a dispatch/network margin.

- Up to the cutoff, dispatching to the remote provider is expected to meet TTFT.
- If the cutoff has passed when a request arrives, `certified_commit` decides
  immediately. It can admit the request locally, commit to serving it locally
  later, or decline it if neither option is feasible.
- A request has no remote cutoff if `remote_ttft_ms=math.inf` or the provider's
  `stream_ms_per_token` exceeds `slo.tpot_ms`.

[Certified Commitment](commitment.md) explains when a request can safely
wait beyond its cutoff.

## Built-in policies { #policies }

| Policy | What happens when the local engine is busy? |
| --- | --- |
| `certified_commit` (server default) | [Certified Commitment](commitment.md) lets a request wait past its cutoff if a local schedule can still meet the TTFT and TPOT targets. |
| `eager` | Offloads immediately if the engine cannot start the request in its next step. |
| `lazy` | Queues requests in arrival order and releases them in batches. Offloads any request still waiting at its cutoff. |

To try `lazy`, pass `--policy lazy` at startup or use `Nimbus(profile, policy="lazy")` in Python.
The [offline example](installation.md#run-a-simulation) runs all three policies on the same requests.

## Delivery rules & step boundaries

The sans-I/O `Router` depends on strict event ordering that `Delivery` enforces
automatically:

- Local stream tokens arriving within a quarter of the shortest predicted
  decode step are coalesced into a single **boundary** (`FirstToken` →
  `Completion` → `Step`), so the policy decides roughly once per engine step.
- Each request keeps at most one pending timer per kind (`cutoff`,
  `latest_local`); timers are invalidated the instant its first token is
  relayed.
- `Nimbus` drives `Delivery` on an `asyncio` loop with a single timer handle.
