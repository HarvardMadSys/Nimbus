# llm_nimbus

Nimbus's decisions, for a host that does its own I/O. In front of one engine
and one remote provider, it decides which requests the engine serves and which
go to the provider, and when, so that each request keeps its TTFT and TPOT. It
imports only the standard library. It is the llm-nimbus distribution, which
installs it alone (Section 4); the distribution's server extra adds a host
ready to run, the process in `server/`.

## 1. What it holds

- `profile.py`: `Profile`, a deployment's calibrated step model, KV pool, and
  limits, its workload's SLOs, and its provider's latency line and prices.
  `Profile.read(path)` reads a profile file.
- `router.py`: the `Router`. It takes timestamped events, an arrival, a first
  token, a decode step, a completion, a timer, a cancel, and a lost cache, and
  returns intents: a `Dispatch` of requests to a route, or a `SetTimer`. It does
  no I/O, reads no clock, and draws no random numbers, so the same events always
  give the same intents.
- `planning.py`: what the SLO-aware policies share, admission and certificates.
- `policies.py`: the six policies, `all_remote`, `fcfs`, `fcfs_cutoff`,
  `fcfs_spillover`, `greedy`, and `certified_commit`, which
  `make_policy(name, profile)` builds.
- `delivery.py`: `Delivery`, the Router with its timers and boundaries, on its
  caller's clock, and the `Summary` it settles each request with (Section 2).
- `driver.py`: `Nimbus`, the delivery layer on an asyncio event loop
  (Section 2).
- `scoring.py`: `slo_outcome`, whether a response kept its TTFT and TPOT, from
  the times its tokens arrived.
- `engines/`: the parts of an SGLang adapter that do no HTTP, in the sglang
  extra: `sglang.py`, which needs numpy, reads the engine's `/server_info` back
  into a profile (`read_back`), checks its contract (`problems`, `warnings`),
  says whether its chat endpoint holds a reply to a JSON response format
  (`formats_replies`), and mirrors its KV cache page by page from the events it publishes
  (`CacheMirror`), with the cached prefix each waiting request counts on; and
  `sglang_events.py`, which needs pyzmq and msgspec too, follows those events
  over ZMQ on an asyncio event loop (`CacheEvents`), at the endpoint the engine
  reports or one the host gives (`subscribe(..., endpoint=...)`). A host writes
  the HTTP calls itself.
- `calibrate.py`: calibration, in the calibrate extra, which needs numpy and
  orjson: it measures the engine a host fronts, through the engine object the
  host gives it, and writes the profile (Section 6).
- `engine_model.py`: an engine modeled on a profile's step model, with the
  Router in front of it through the delivery layer on a scripted clock, which
  tests run in place of a real engine.
- `server/`: a host of the library, in the server extra, and no part of what the
  rest imports: one process in front of an engine, SGLang or llama.cpp, that
  serves an OpenAI-compatible endpoint, streams what the engine takes, and
  declines the rest back to its caller, which owns the remote route.
  [server/README.md](server/README.md) says how to run it, and
  [server/ARCHITECTURE.md](server/ARCHITECTURE.md) how it works.

Run the [core tests](../tests/core/) from the repository root with
`python -m unittest discover -s tests/core -t .`.

## 2. The driver

The Router counts on rules about how its events reach it, and checks none of
them. `Delivery` keeps them, on its caller's clock:

- Tokens that a local stream produces within a quarter of the shortest decode
  step the profile predicts form one boundary, so the policy decides about once
  a step.
- A boundary reaches the Router as one batch, in a fixed order: first tokens,
  then completions, then one `Step` that names each resident once for every
  token it produced. All three events carry the time the boundary is delivered.
  The resident's pace counts from the first token's observation.
- A chunk may carry several tokens. A response's first is its first token, and
  the rest count toward the `Step`. A report of no tokens counts for nothing.
- A request has at most one pending timer of each kind, and a later `SetTimer`
  replaces it. A request's timers end once its first token is relayed, and once
  the Router releases it.
- Timers and boundaries due at the same instant are delivered in the order they
  were set.

A host on a clock of its own, such as a simulation, drives `Delivery` itself:
it passes every time, from one monotonic clock, asks `next_wake_ms()` when the
layer next needs a call, and takes what is due from `poll(now_ms)`, one item at
a time, writing each item's dispatches before it takes the next. Each method
that may route a request returns its dispatches, in the Router's order.

`Nimbus` runs `Delivery` on an asyncio event loop, with one timer handle set to
its next wake-up time. A host builds one for its engine, with the profile, a
policy, the event loop, and the callbacks it needs, and calls `close()` as it
stops:

- `on_dispatch(request_id, route)`, for each request the Router routes, in the
  Router's order: the host writes the request to that route at once.
- `on_applied()`, once after each set of intents is applied.
- `on_settled(request_ids)`, once a boundary's intents are applied, with the
  local requests that completed in it.

Then, for each request, the host:

- admits it with `arrive(request_id, prompt_tokens, ...)`, which refuses an id
  still held, with, where the host owns the remote route, that route's
  expected first-token latency, `remote_ttft_ms`, which the cutoff then
  counts from instead of the profile's provider line;
- reports each chunk of a local stream with `tokens(request_id, count)` and its
  end with `complete(request_id, output_tokens)`, and a remote stream's first
  token and end with `remote_first_token(request_id)` and
  `remote_complete(request_id, output_tokens)`;
- reports a waiting request's lost cache with
  `cache_lost(request_id, cached_tokens)`, and a client that left or a stream
  that failed with `cancel(request_id)`;
- once the request has ended, a local one in `on_settled` and any other after
  the call that ended it, calls `settle(request_id, token_ms)`, which returns
  its `Summary`, with its decision label and SLO outcome, and releases it.
  A local stream can omit `token_ms` to use the observations already reported.

For a delayed local report, pass `observed_ms` to `tokens`, `complete` or
`cancel` on the same monotonic clock. For a count gathered over an interval,
`tokens` spreads it from `observed_ms` to `last_ms` and returns the stream's
list of arrival times. Treat that list as read-only. Cancelling before the
boundary counts what the stream has already produced. At shutdown,
`Nimbus.flush()` delivers the gathered boundary at the current time and
leaves future timers alone.

A host may take a request as a `Lease` instead, an async context that
admits it and returns once the Router routes it:

```python
async with nimbus.lease("r1", prompt_tokens=1_200) as lease:
    if lease.route == "local":
        async for chunk in engine.stream(ids):
            lease.tokens(chunk.count)
    else:
        ...  # lease.decision says why; the host sends it where it will
summary = lease.summary
```

A request routed as it arrives enters without yielding to the event loop; one
held enters at the timer or boundary that routes it, a turn of the loop later
than a callback would write it, so a host that must write a dispatch at once
takes the callbacks. Leaving the block settles the request: a local one once
the boundary with its completion is delivered, a remote one at once, with the
tokens reported or the count `done(output_tokens)` gives. Leaving on an
exception settles it as failed, and on a cancellation, while it waits for its
route too, as cancelled; the exception goes on.

`requests` reads the requests the Router holds, never to write them;
`decision(request_id)` says why one took its route; and `snapshot()` gives the
policy's view. Every time the library is given comes from one monotonic clock,
the event loop's for `Nimbus`.

## 3. What a host owes

The library decides, and its host does everything else. A host must:

- give each request's exact prompt length in tokens, from the engine's own
  tokenizer and chat template, when it arrives;
- say how many of those tokens the engine holds cached, or 0, and report when a
  waiting request's cached prefix shrinks;
- report every token of a local stream as it arrives;
- be the only sender of requests to the engine, and run on its machine;
- write a dispatched request to its route at once;
- serve with a profile calibrated for that engine, model, and provider.

## 4. Install and a first host

The llm-nimbus distribution holds this directory and nothing else, and needs no
other package; its sglang extra adds numpy, pyzmq, and msgspec for SGLang's
parts, its calibrate extra numpy and orjson for calibration, and its server
extra what the process in `server/` needs. From the
repository's root, `pip install .` installs it,
`pip install '.[sglang,calibrate]'` with the extras, and
`uv run --locked python scripts/check_wheel.py` builds its wheel and checks it
in an environment of its own. The shortest host admits a request and writes
what comes back:

```python
from pathlib import Path

from llm_nimbus import Delivery, Profile

nimbus = Delivery(Profile.read(Path("profile.json")), "certified_commit")
for dispatch in nimbus.arrive(now_ms, "r1", prompt_tokens=1_200):
    ...  # write dispatch.request_ids to dispatch.route, at once
```

The host then calls `poll(now_ms)` at each `next_wake_ms()`, reports tokens and
ends, and settles each request (Section 2).

## 5. The API at a glance

`llm_nimbus` exports these names, and `__version__`:

- `Delivery`, `Delivered`, `Summary`: the Router with its timers and
  boundaries on the caller's clock, what one item delivers, and a request
  once it ended (Section 2).
- `Nimbus`, `Lease`: `Delivery` on an asyncio event loop, with its callbacks,
  and a request through it as an async context.
- `Profile`, `StepModel`, `SLO`, `Provider`: a deployment's profile, its step
  model, its SLOs, and its provider's line and prices.
- `Router`, `Policy`, `RequestState`, `Snapshot`: the sans-I/O Router, the
  interface every policy keeps, what the Router knows of a request, and what a
  policy sees at an event.
- `Arrival`, `FirstToken`, `Step`, `Completion`, `Timer`, `Cancel`,
  `CacheLost`: the Router's events.
- `Dispatch`, `Mark`, `SetTimer`: a policy's actions and the Router's intents.
- `make_policy`, `POLICIES`: the six policies, by name.
- `slo_outcome`: whether a response kept its TTFT and TPOT.
- `ModeledEngine`: an engine modeled on a profile's step model, on a scripted
  clock.

SGLang's parts, with the sglang extra, are imported from their modules:
`llm_nimbus.engines.sglang` for `read_back`, `problems`, `warnings`,
`formats_replies`, and `CacheMirror`, and `llm_nimbus.engines.sglang_events` for `CacheEvents`.

## 6. Calibration

A host serves with a profile calibrated for its engine, model, and launch
flags, and through its own client. `llm_nimbus.calibrate`, in the calibrate
extra, makes one:

```python
from llm_nimbus.calibrate import calibrate

profile = await calibrate(
    engine, model, vocab_size, "coding", seed=None, out=Path("profile.json")
)
```

It runs the workload's sweep of static batches, fits the step model, sets each
margin from the fit's residuals, validates on holdout cases it measures live,
and writes the profile only if they pass, with every run as a row beside it.
The module's docstring gives the method step by step.

Calibration opens no connection. The host gives the engine as it reaches it,
the object it serves with, and calibration sends every probe through it, so
the times are read on the host's clock and the fitted intercepts hold that
host's dispatch lag. `Engine` in the module lists what the object needs:

- `name`, and `info`, `describe`, `read_back`, `problems`, and `warnings`: the
  engine's configuration, what the provenance records of it, the profile with
  the limits it actually has, and the settings that break the contract or cost
  accuracy;
- `decode_by_rows`: whether calibration measures the decode step at each
  resident count of a grid, true on llama.cpp, whose step is no line in its
  residents, and the step model reads a step off those points
  (`StepModel.decode_rows_ms`);
- `flush`: empty the engine's cache, which every run starts from;
- `claim`, `acquire`, and `release`: a request's life on the engine, as the
  host does it when it serves;
- `upstream`, the host's client (`Client`): `now_ms`, the clock its plans run
  on, `stream(path, body)`, which posts a completion and yields its events, and
  `aclose`. Each event (`Chunk`) says when it arrived (`arrived_ms`), how many
  tokens it carries (`tokens(counted)`), and its usage, with `cached_tokens`.

A new profile gets the TPOT and an empty TTFT budget and provider, which the
operator fills in before serving; one written over an existing profile keeps
that profile's SLO and provider. These four names are provisional until a
second host has used them.
