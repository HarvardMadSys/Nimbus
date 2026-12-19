# Nimbus architecture

This file is for reading or changing Nimbus's code: the problem it solves, how
the code is laid out, the invariants that hold it together, the default policy,
and the models it plans with. [README.md](README.md) says how to set Nimbus up
and run it.

Nimbus is one process in the request path. It speaks the OpenAI-compatible API
to its caller and to a serving engine on one GPU, holds every request in its own
queue on its own clock, and decides for each whether the engine serves it, and
when. A request the engine does not take it declines back to its caller, which
owns the remote route and sends the request to its provider (Section 5). It
controls what the engine takes and the dispatch times, observes the token streams
it relays, and leaves batching, chunking, and memory to the engine, which it asks
to keep a contract (Section 4). The default policy keeps a request local past its
cutoff, the last moment the remote route could still meet its first-token
deadline, only with a certificate: a plan of the GPU's next steps, under the
profile's model of the engine (Section 6), in which every request committed to
the engine meets its SLOs (Section 3.1).

## 1. Setting

A router has four levers and no others:

- the route, the local engine or, by declining the request, its caller's remote provider;
- the dispatch time, since it may hold a request;
- the parameters it forwards;
- aborting a request it dispatched.

It observes every token it relays, with a timestamp, each response's usage, which
counts the tokens, and whatever the engine reports.

Each request carries the two SLOs README.md Section 2 sets out: a TTFT deadline,
counted from when the router receives the request, or from when its caller did
(README.md Section 6.2), and a mean TPOT, from its first token to its last. The
router does not know output lengths, so it paces every response to its pace
targets, token k due (k - 1) TPOTs after the first. It aims to meet both SLOs
while leaving the provider as little as possible.

Admission reserves KV for the prompt plus an output allowance: 4,096 tokens,
or less when the context or the client's output limit, `max_tokens` or
`max_completion_tokens`, leaves less. A sim request's limit is the exact length
of its response, so the router plans without it (README.md Section 6.2).

A request's prompt plus output must fit the model's context on either route, and
the router refuses one that does not. The engine's context can be shorter, as
llama.cpp's slots are: a request past it is declined as it arrives, whatever the
policy, when its prompt plus its output limit, or without one plus the output
allowance, does not fit (`Profile.holds`). The engine must hold a sim request's
exact length, so its limit counts there, though no plan uses it.

## 2. Structure

```text
                    one machine                                 elsewhere
  +------------------------------------------------+     +------------------+
  |  CPU                            |  GPU         |     |  the caller's    |
  |  router process  -- local --->  |  engine      |     |  provider        |
  |  (OpenAI API)                   |              |     |  (OpenAI API)    |
  +------^---------------+--------------------------+     +---------^--------+
         |  requests     |  streamed tokens, or 409: declined       |
         |               v                                          |
       caller, a gateway  ------------ declined requests -----------+
```

One process speaks the OpenAI-compatible API to its caller and to the engine.
Inside, a request passes through four parts, and only the policy contains
judgment.

```text
  caller
    |  request                                       ^  tokens, relayed on arrival,
    v                                                |  or a decline
  +------------+         +---------------------------+   snapshot   +----------------+
  | server     |-------->| router                    |------------->| policy         |
  | render,    | events  | queue and clock: cutoffs, |<-------------| admission,     |
  | tokenize,  |         | latest local starts       |   actions    | certificates   |
  | session id,|         | state: requests, KV,      |              |                |
  | telemetry  |         | outputs                   |              +----------------+
  +------------+         +-------------+-------------+
                                       | dispatch(batch, route)
                         +-------------+-------------+
                         v                           v
                +-----------------+         +-----------------+
                | local route     |         | remote route    |
                | token ids in,   |         | 409 to the      |
                | engine contract,|         | caller, with    |
                | cache mirror    |         | the decision    |
                +--------+--------+         +--------+--------+
                         v                           v
                     engine, GPU              the caller's provider
```

The parts map onto the packages:

```text
llm_nimbus/         the library the router decides with, on the standard library alone
  profile.py        the profile: step model, SLOs, provider, limits, margins
  router.py         the Router: queue, clock, state, events, and actions, with no I/O
  planning.py       what the SLO-aware policies share: admission and certificates
  policies.py       the policy registry
  delivery.py       the Router's boundaries and timers, on its caller's clock, and each request's summary
  driver.py         the delivery layer on the event loop, woken by one timer
  scoring.py        whether a response kept its SLOs
  calibrate.py      calibration, in the calibrate extra: the sweep, the fits, the margins, and the validation, through the engine its host gives it
  engines/          SGLang's parts, in the sglang extra: its settings read back, contract checks, cache mirror (sglang.py), and event subscriber (sglang_events.py)
  engine_model.py   an engine modeled on the profile's step model, on a scripted clock
  server/           the router as a process, in the server extra
    __main__.py     python -m llm_nimbus.server: the command line and startup
    calibrate.py    python -m llm_nimbus.server.calibrate: gives the library's calibration the engine as the router reaches it
    service.py      ASGI app and asyncio layer: OpenAI-compatible API in, streamed tokens or a decline out
    sockets.py      bind either Unix socket and remove it on shutdown
    leases.py       the SGLang lease protocol, Unix listener and gateway client
    tokenizer.py    the model's tokenizer and chat template, and a request's variables, tools, and messages
    engines.py      each engine's limits, contract check, load, and slots, and SGLang's HTTP calls and aborts
    upstream.py     the upstream to the engine, on keep-alive connections of its own
    telemetry.py    the per-request record, its writer, and its latency readings
tests/
  fixtures.py       the profile shared by both suites
  core/             Router, driver, delivery, and policy tests
  server/           server tests, mock transports, and a fake llama-server
```

`Service` in `service.py` owns the engine, its upstream, and the driver,
`Nimbus` in `llm_nimbus/driver.py`, which holds the delivery layer, `Delivery`
in `llm_nimbus/delivery.py`, and through it the Router. The Router's events
and actions, `RequestState`, and `Snapshot` live in `router.py`, the `Planner`
the SLO-aware policies share in `planning.py`, and `Profile`, with its
`StepModel`, `SLO`, and `Provider`, in `profile.py`, all in `llm_nimbus/`.

- **Server.** The ASGI app and the asyncio layer around the Router: it tokenizes each prompt (Section 2.2), hands the driver each request's arrival, cancel, and lost cache, and its stream's tokens and end, and the driver gathers a local stream's tokens into boundaries and fires the Router's timers; the server relays the engine's stream in the client's format, declines to its caller a request the Router routes remote (Section 5), and writes one telemetry record per request, from the summary the driver settles it with. It serves the endpoints README.md Section 6.2 lists.
- **Router.** Owns the queue, the clock, and the state, and has no I/O: it consumes timestamped events and returns what to send where and when, so the server feeds it in production and scripted events under a virtual clock test it (Section 7). At each event it hands the policy a snapshot, applies the actions that come back, and returns dispatches and timers: each request's cutoff, where it has one, from the profile's provider line or the remote latency its host gives, and its latest local start. It routes an arrival the engine's context cannot hold remote at once, before the policy sees it (Section 1).
- **Policy.** One interface: an event and a snapshot in, actions out, and never a socket. `--policy` selects it from the registry (Section 3.2). The physics it plans with is the profile's step model (Section 6).
- **Engine.** The object `--engine` selects, for what differs between engines: limits and settings at startup (Section 4), load, the mirror of the engine's cache (Section 2.1), the fields a local request needs, such as its llama.cpp slot or its SGLang request id, the abort of a local request whose stream the router ends early, and the flush. The `generic` engine, for one with nothing beyond the OpenAI-compatible API, does none of this.
- **Upstream.** One streaming class, for the engine, which writes a request as its stream starts (Section 2.2), keeps connections ready for the streams to come, timestamps each chunk on arrival, aborts by closing the stream, and fails a stream that carries an error event or an error status. The router sends the engine token ids (README.md Section 6.2).

The policy's boundary carries seven events and three actions, nothing else:

- events: an arrival, a first token, a decode step, a completion, a timer, a cancel when a client leaves or a stream fails, and a lost cache, when another request takes the llama.cpp slot that held a waiting request's prefix (Section 2.1);
- actions: dispatch requests to a route, which the server answers with a decline when the route is remote; mark a waiting request as a commitment.

### 2.1. Signals from the engine

The state records what the router dispatched and when; four feeds, fastest
first, tell it the rest. Only the first is needed to serve.

- **The streams.** A local stream's first chunk marks its prefill's end, and later chunks carry its decode tokens.
  - Counting: a chunk carries as many tokens as the running output count the engine streams with it grew by, SGLang's in its usage and llama.cpp's in its per-token timings, which counts every token of a chunk the engine merged; without a count, a chunk with output is one token (`tokens_in` in `upstream.py`). TPOT divides by the tokens a response produced, not its chunks (`tokens_produced` in `llm_nimbus/scoring.py`).
  - Boundaries: the driver gathers the chunks that arrive within a quarter of the shortest decode step the profile predicts into one boundary, so the policy decides about once a step. The router counts the engine's decode steps from the tokens themselves, a resident's latest token coming from the steps run when its first token came plus one per token since, so the count holds however chunks fall into windows.
  - Timers: a request's timers stop acting once its first token is relayed, since its client then has output that no other route may follow.
  - The last chunk carries the finish reason and usage, whose cached-token count the telemetry records beside the router's estimate.
- **Cache events**, where the engine publishes them: every page of KV it stores or evicts, with its tokens and its parent page. The engine object mirrors them, keyed by a rolling hash of each page's prefix, and counts a prompt's cached prefix as the engine's prefill matches it (`CacheMirror.estimate` in `llm_nimbus/engines/sglang.py`), up to a scheduler step of event lag.
  - A store or removal is checked in full before the mirror changes a page or splits a long run. The subscriber skips malformed events. A prompt known only through `prefix_ids` can reuse whole pages through that prefix and at most through the penultimate token of the full prompt.
  - Hybrid models resume only where the engine saved recurrent state, at the end of a stored run. SGLang can evict a state without evicting its KV pages. The mirror keeps the newest states up to the engine's slot count, refreshing a match at dispatch whenever the full prompt is known, on HTTP and lease dispatches alike; a partial `prefix_ids` grant counts reuse within that prefix without reordering the saved states.
  - Waiting requests: a request's estimate falls while it waits if what it rests on leaves the mirror, and the router plans it with what remains (`CacheLost`); it never rises.
  - The stream: the engine's publisher binds and the router connects, to `--kv-events-endpoint` when given or to the endpoint `/server_info` reports, as vLLM's and SGLang's event consumers do; an endpoint the publisher would connect to instead is logged as an error. A gap in the batches' sequence numbers, from dropped batches or a restarted engine, starts the mirror over, and the router logs an error if the engine prefills requests while no batch arrives.
  - The mirror starts empty, so the router and the engine start together (Section 2.4).
- **Slots**, on llama.cpp, which publishes no cache events: each slot keeps the last prompt it ran, and the router chooses the slot of every local request, so it mirrors each slot's prompt itself (Section 4). A request claims, as it arrives, the idle slot whose prompt it continues, as a session's next turn does, and loses it, as a lost cache, to a request sent when every idle slot is claimed; a request sent while every slot runs waits in the router for the first slot released (`LlamaCpp` in `engines.py`).
  - Checkpoints: on a sliding-window or recurrent model, once the cache recycles a slot's window, a prompt resumes a slot's prompt only at a context checkpoint, which the engine saves by running a prompt's last tokens in passes of their own. The router mirrors the checkpoints at llama-server's default flags, plans the passes that save them, and counts reuse as the engine resumes.
- **The load snapshot**, where the engine offers one, read every `--poll-interval` seconds: its running and waiting requests are checked against the router's residents and in-flight requests, and a disagreement of three or more requests that lasts 40 polls in a row is logged, since single polls disagree whenever requests are in transit between the two or the engine reads its load mid-pass.
- **Static limits** from the engine's information endpoint at startup, or, for what llama.cpp does not report, from a probe of a few requests (README.md Section 4.2): KV capacity, running-request cap, chunk size, KV page size, context length, how the engine composes its passes, the decode steps it runs ahead of the router (Section 2.2), whether its chat endpoint holds a reply to a JSON response format, and the settings the contract requires. A KV pool or context smaller than the profile's, the running-request cap, the chunk size, the page size, the pass composition, and the steps ahead are read back into the profile the router serves with, since planning past them would make the engine retract or queue, and planning another engine's passes would mistime every token.

`GET /router/state` reads the driver's snapshot, the profile and the adapter's
`cache_state()` without calling the engine. Only commitments still in the queue
count toward `committed_waiting`. If a load poll fails, `engine_sync` keeps the
last good sample and the router's count at that poll. The age of that sample
and the age of the last cache batch use the monotonic clock, since the Router's
clock stands still between events.

The engine need not provide:

- a per-iteration callback, since tokens mark steps;
- a per-request hold, since the router holds;
- a priority lever, since the router orders by dispatch time;
- a patch.

### 2.2. Transport and colocation

The router runs on the CPU of the engine's machine. Its caller reaches it over
HTTP on a TCP port or a Unix socket (`--listen unix:///run/nimbus/router.sock`).
The router binds both Unix paths before probing the engine. It passes Uvicorn
the HTTP descriptor and asyncio the optional SGLang lease socket. The same
`bind_unix_socket` context owns each path. Any existing entry makes the
bind fail. On shutdown, including SIGTERM, the router unlinks the path only if
it still names a socket with the device and inode recorded at bind time. The
deployment cleans up the runtime directory after a crash.

At local dispatch, `Service` saves the request id, decision and cached prefix
estimate for the response headers (README.md Section 6.2). It does so before
starting the stream, which can fail and release the request before the app
reads its first frame.

With `--lease-socket` a gateway can stream from SGLang itself (README.md
Section 6.6). The HTTP and lease paths share request ids, cache claims,
admission, timers and settlement. Both wait for an outstanding cache flush
even when its original caller disconnects.

- One bidirectional connection carries v1 MessagePack arrays. Each starts with a tag and follows the field order in `leases.py`. A four-byte big-endian length bounds the payload to 1 byte through 16 MiB. The server sends `Hello` first.
- Each `Acquire` waits independently, paired by `seq` with its `Admitted`, `DeclinedFrame`, `AcquireError` or `CancelAcquire`. The budget pays for `elapsed_ms`, time from `sent_mono_ns` through receipt, and tokenization. A positive `deadline_mono_ns` lets the client update the remaining budget on receipt of a decline.
- A grant carries SGLang's `rid`, the estimate at dispatch and a lease id scoped to the boot and the owning connection. The server checks `expires_mono_ns` on every report as well as at periodic scans. Zero disables expiry. A late report triggers `Revoked`. A valid `Sent`, `FirstToken`, `Progress` or `Heartbeat` earns a `Renewed` while expiry is enabled.
- The client sends first tokens promptly and batches running counts once per turn of its loop. While writes drain it keeps one count and heartbeat per stream, preserves the order of each stream's reports and reserves queue space for controls. A stalled peer that exceeds the write budget loses the connection.
- `Complete` and `Release` include any pending progress with its first and last observations. The driver spreads the increase across that interval. Any further output in the final usage counts at the end. `Release` cancels with an optional abort. Expiry or disconnect aborts by `rid`. Disconnect also cancels pending acquires.

`Delivery` uses the receipt clock to gather local reports from either path.
All events in a boundary carry its delivery time. A first observation
(`observed_ms`) sets the resident's pace in that very decision. A first report
already past its window reaches the planner immediately. A cancellation counts
the stream's buffered tokens without advancing other streams. Settlement scores
the observations once. At shutdown the driver disarms its timer and delivers
the gathered boundary at the current time, leaving future cutoffs unfired.

- **Tokenize once, in the router.** The policy needs the exact prompt length at arrival, so the server tokenizes there, on a clock that started when the request was received, so the template and the tokenizer spend the request's own budget, with the model's tokenizer and chat template loaded from the same files the engine uses, no weights. Encoding runs in a worker thread, since the tokenizer releases the GIL, and the ids go to the engine as the prompt, to its completions endpoint or, for a chat request, to its chat endpoint beside the conversation, so the engine never tokenizes and the two counts are one. An engine whose chat endpoint takes no ids, as llama-server's, renders the conversation again, and the startup probes are what hold the two counts together. A declined request's caller sends its provider the messages, which renders its own template, so the router's count serves only the cutoff there. At startup three probe conversations, one with a tool on offer and its call and result in the history, go through the engine's chat endpoint with one output token, the engine rendering them by itself, and the engine's reported prompt count must equal the router's, or the router refuses to serve: that catches tokenizer or template drift without an extra endpoint.
- **The engine splits a chat reply.** How a model writes its reasoning and its tool calls is the engine's to know: a chat request the engine takes goes to the engine's chat endpoint, which splits the reply into reasoning, answer, and tool calls with the parsers it was launched with, and the server relays each chunk under its own id for the request, so it holds no model's format and a new model needs no code here. It asks the engine for the running output count with every chunk, which counts the tokens the engine's parser held back and the token that closes the reply, and keeps that count from the client but on the stream's last chunk. To render the prompt the engine would, it puts the tool calls a client sends back in the shape the templates take (`tokenizer.py`) and hands the template each tool as the engine's chat endpoint does (`engines.py`): SGLang's writes a missing description or parameters as null, and gives a function its tool's `defer_loading`, by which GLM's template hides a deferred tool. A template that fails on such a null, as GPT-OSS's does on a description, gets an empty description instead. A model whose template renders no conversation with tools skips the tool probe at startup, with a warning.
- **One streamed connection per request.** Localhost HTTP with keep-alive adds well under a millisecond per token. Each upstream's connection pool is uncapped, since every running response holds a connection.
- **A dispatch is written at once.** The upstream streams over keep-alive HTTP/1.1 connections of its own, read with h11, and a dispatched stream's task starts eagerly (Python 3.12 on), so its request goes onto an idle connection as the dispatch is applied, before the event loop runs another callback, such as another timer's decision or a relay. Through httpx, a request reached its socket twelve loop iterations after its stream started, each behind every callback then queued, and a busy router's iterations take milliseconds, so a request dispatched at a boundary left late by whatever the router did meanwhile. Streams connect directly, without proxies from the environment, and httpx still serves the engine's other endpoints, but aborts. The upstream stamps a chunk when its bytes arrive, and telemetry records when each request was written (README.md Section 6.4).
- **Connections are opened before they are needed.** A burst of sends that opened its own connections held the router's loop up for tens of milliseconds. So the server keeps the engine's pool ready for the streams that may soon need a connection, as the requests' states change: one for each waiting request the engine has room to start. The pool opens what it lacks in the background, a few at a time, so connections open as requests arrive rather than when they are sent, and it opens another when the engine closes one it kept idle. A stream that leaves the pool empty still has a spare opened.
- **Cache events yield the loop by time.** The engine object applies the engine's cache events on the router's event loop, and a long prompt's pages, or batches that queued up and arrive without the receive waiting, held the loop for tens of milliseconds, so a request declined at its cutoff left that late, past the margin. So applying them yields to the loop whenever it has run two milliseconds, across batches as well as within one, and a long run of pages applies in parts, only the last of which ends at the run's recurrent state.
- **The engine runs ahead of the router.** By the time a step's tokens reach the router, a busy engine has started the next step, and under SGLang's overlap scheduler, which forms each step while the one before it runs, formed the one after it too: a batch sent then joins the step after those, so dispatch lag is a step or two whatever the transport. The profile counts them, `steps_ahead`, one for llama.cpp and SGLang without the overlap scheduler and two with it, as the engine adapter reads back at startup, and every plan starts behind them (Section 3.1). The plans count the step in flight from its tokens' arrival, though it began a little before, so they hold a little slack. An idle engine runs nothing ahead, and calibration times every step at the router, so its fitted intercepts hold an idle engine's dispatch lag (Section 6.1).

Colocation costs a few cores: the per-token relay the engine's own frontend
already does, plus small decisions.

### 2.3. When a decision runs

```text
  GPU     |====== step k ======|====== step k+1 ======|====== step k+2 ======|
  engine  tokens of step k ----^                      ^
  router  state update, microseconds                  |
          decision for boundary k+1, computed under step k ----> dispatch here
```

The engine never waits for the router. A slow decision delays only the
router's own work:

- the next dispatch;
- that step's relay to clients;
- a timer that fires meanwhile.

A dispatch already made is not among them: its request is written as the
dispatch is applied (Section 2.2).

The policy plans from the state the in-flight action leaves, and a certificate
survives completions and arrivals, so the decision for boundary k+1 is computed
under step k with a whole step as budget; a late decision takes effect a step
later, ordinary dispatch lag. Most boundaries decide nothing and return in
microseconds; the rare heavy one, dozens of residents and several admissible
candidates, costs a fraction of its step.

Two rules fix when the policy decides. An arrival or a timer while the GPU is
busy is answered at once only for a cutoff decision or an arrival no local
service can meet, and otherwise waits for the next boundary; an idle GPU is its
own boundary, and nothing more goes local while a batch prefills (Section 3.1).
And every plan starts at the next moment the router can send a batch: at a
boundary, now, and otherwise where the action in flight leaves the GPU, a prefill
batch's end with its members as new residents, each resident it found as many
tokens further as a mixed engine's passes give, or the decode step's predicted
end with every resident one token further. The engine does not wait for the
decision: a batch sent then waits behind the decode steps the engine runs ahead
of the router (Section 2.2), which every plan counts before each of its batches.

### 2.4. Invariants

What holds the parts together, much of it an absence:

- The Router does no I/O and reads no clock: every event carries its own time, so scripted events under a virtual clock drive it exactly as the server does.
- A policy reads the snapshot and returns actions; it never writes a request record and never touches a socket.
- The prompt length the engine runs equals the count used for admission, including when the caller supplies that count (Section 2.2).
- The SLO-aware policies hold every request in the router until it goes, so the engine's queue stays empty and its FCFS order is the router's, and they send nothing more locally while a batch prefills (Section 3.1).
- Once a client has its first token, no timer acts on the request and no other route follows it.
- What the router holds for a request, its record, its KV reservation, and its slot or claim on one, is released however the request ends: it completes, its client leaves, or its stream fails.
- Every local request carries an explicit output limit within the engine's context, and no request the engine's context cannot hold goes local.
- The serving path uses only the OpenAI-compatible API, with an engine's own request fields such as llama.cpp's slot; engine-native endpoints appear only in the startup check, the load poll, the cache events, and the flush.
- The process keeps no state across restarts: its mirror of the engine's cache starts empty, so a restart of either the router or the engine restarts both, with cold state.

## 3. Policies

The policies are the library's, and speak of sending a request remote, or to
the provider: the server declines such a request to its caller, whose provider
serves it (Section 5).

### 3.1. Certified commitment

A request's cutoff is its TTFT deadline less the remote route's first-token
latency for its prompt with nothing cached, which its caller gives or else the
profile's provider line does, and the provider's margin for the decline and the
caller's dispatch: until then the remote route can still meet the deadline. A
certificate is a plan of the GPU's next prefill batches and decode steps, under
the profile's step model, that prefills every committed request by its TTFT
deadline while every resident keeps its pace targets through its output
allowance, with no resident completing. Its batches are FCFS queue prefixes
whose members meet their TTFT deadlines, whose reservations fit the KV pool and
the running-request cap, and after which every resident, old or new, keeps its
pace targets through its allowance. On an engine that mixes, a batch's prompts
must also get their first tokens together, with its last pass, since each is
paced from its own. While residents decode, each batch follows at least the
decode steps the engine runs ahead of the router (Section 2.2), since the
router sends a batch at a boundary, or once the batch before it has its first
tokens, and the engine takes it only after them. The plan also decodes whenever
the next request cannot start yet, and before a partial batch when one decode
lets the batch take more. The admission checks ask the same of a batch
dispatched now, behind the steps ahead, except that they add the context limit
and check pace targets only through the decode step that follows it.

```text
  arrival --> waiting --+-- dispatched in a boundary's batch -----------> local
                        |
                        +-- cutoff, certificate ----> committed --------> local
                        |
                        +-- cutoff, no certificate -------------------> remote, TTFT met

  local: dispatched --> prefilling --first token--> decoding --last token--> done
  remote at arrival when no dedicated prefill on an idle GPU can meet TTFT,
  or, before the policy sees it, when the engine's context cannot hold it
```

- **Arrival.** The router sets the TTFT deadline, the cutoff, and the latest local start, and arms timers for the last two. A request that no dedicated prefill on an idle GPU could serve on time goes remote at once, as does one the engine's context cannot hold, which the policy never sees (Section 1). The rest wait in the router, so the engine's queue stays empty and its FCFS order is the router's.
- **Boundaries.** At each decode step's end, local completion, and prefill batch's end, once every member has its first token, and at once on an idle GPU, the policy dispatches the stored plan's next batch, grown by each waiting request, in FCFS order, that passes the admission checks and leaves a certificate for the remaining commitments. A plan's batches go out one at a time, each once the decode steps the engine runs ahead of the router reach its place in the plan, so it starts where the plan put it, and a prefill-first FCFS engine runs the batch the certificate assumed; dispatching earlier would let the engine merge batches the plan kept apart. The router crosses off a plan's decodes as the decode count passes them, counting from the end of the prefill the plan follows, so the decodes an engine finishes before starting a prefill do not count against the plan.
- **Cutoff.** With a certificate that adds the request, it commits, and the plan says when it goes; otherwise it goes remote now and meets TTFT by the cutoff's definition. A request the remote route cannot serve on time even at once has its cutoff before it arrives, so it reaches this decision at arrival. A request with no remote route at all, since its caller has none for it or the provider streams slower than the TPOT, has no cutoff: it tries to commit at arrival and again at its latest local start, when it goes remote if it still cannot.
- **Chunks.** Within a chunked batch the engine samples each member's first token when its own prefill ends, a chunk or more before the batch's end. Prefilling first, the plan books every first token at the end, conservative for TTFT and exact for the residents' pause, though a member whose own prefill ends sooner is paced from the token it really gets: it waits out the rest of the batch behind its pace, and misses TPOT if its response ends before its decodes make that up; mixing, it books each at the end of the pass that finishes it (Section 6). Nothing more goes to the engine until every member has its first token, since the engine would fit a new prompt into the batch's last chunk and delay the members still prefilling.
- **Mixed passes.** On an engine that mixes, a batch prefills in passes that each decode every resident, and every token a pass gives a resident must meet its pace target, while the batch's prompts must all finish in its last pass, whichever residents end. A resident that ends hands its decode row to the prompts, which can make a later pass end later, so each pass is checked at a bound on how late it can end (Section 6), and a batch the plan dispatches later, or one sent now behind the steps ahead, allows for residents that end before it. A resident that ends can also let a batch finish in fewer passes than the plan counted on, leaving the other residents short of the tokens it assumed, so the plan waits one decode step for each pass skipped before its next batch: each such step produces the token the skipped pass would have, no later, since that pass's bound allows for the step in its place (Section 6).
- **Slot order.** llama.cpp fills each pass with prompt pieces in the order of its slots, not the order sent, and the router puts each request in the slot that holds its cached prefix, so it cannot also order the slots. A batch of several prompts therefore goes out only if no pass it takes is full, so that every pass takes each prompt's next piece whatever the order; a longer one waits for the next batch, and one prompt alone may take any number of passes.
- **Cache.** A request's cached prefix is what the engine's mirrored cache holds of its prompt at arrival, lowered while it waits if the engine evicts it, and plans charge prefill only for the rest. The provider's cache is invisible, so the profile's line assumes nothing is cached there. The engine's reported count is recorded beside the estimate the request was planned with.

The router replans at every observed step rather than following steps it
predicts, and it dispatches a plan trusting the engine to run it, which the
contract makes true up to dispatch lag and chunking. Its step durations are the
profile's step model plus a margin (Section 6).

### 3.2. The registry

`--policy` selects a policy from the registry in `policies.py`, whose entries
README.md Section 6.3 lists. The SLO-aware ones share the admission checks and
certificates of `planning.py`: `certified_commit` is Section 3.1, and `greedy`
admits at each boundary what the checks allow, holds no plan, and sends a
request still waiting at its cutoff remote.
The baselines plan nothing: `all_remote` sends every request to the provider.
The FCFS ones without a cutoff dispatch at arrival and leave the order to the
engine's scheduler; those with one hold requests and release them in arrival
order, a batch at a time, once every request released has its first token, as
much as the engine's next pass takes, and send one still held at its cutoff to
the provider; those with spillover dispatch an arrival only if the engine could
start it at its next boundary, which they read from the router's state, and send
any other to the provider at once. The engine's scheduler prefills first or
mixes as it was launched, and each FCFS baseline serves either kind.

## 4. Engine contract

Any engine the router fronts must:

- serve an OpenAI-compatible streaming completions endpoint that takes token ids as the prompt, streams every token, and reports usage with prompt and completion tokens, and cached tokens where it counts them;
- schedule with a fixed chunking rule, either prefill before decode or mixing a decode of every running request into each prefill pass, which the step model covers both of, taking prompts first come first served or in the order of slots the router chooses;
- never retract a request the router's reservations admitted, which the router makes rare by keeping every running request's prompt plus allowance within the pool: outputs that outgrow their allowances can still exhaust it, and SGLang then retracts a request, as it would under its own reservations;
- stop a request the router aborts, once its stream closes or once the router names it to the engine's abort endpoint, as SGLang needs for a request without its first token, which it otherwise stops only seconds later;
- receive only requests the router sent or granted a lease for.

SGLang meets the contract with its defaults, and mixes when launched with
`--enable-mixed-chunk`, which the router reads back and plans at the cost
calibration measures on the mixing engine (Section 6.1). llama.cpp's
llama-server always mixes and fills each pass in slot order, so the router
chooses every local request's slot and measures the passes with a probe at
startup (`engines.py`). README.md Section 4 pins each engine's release and gives
the settings the contract needs and what the router checks before it serves.

## 5. Remote route

The remote route is the caller's: a gateway that sends the router the requests
the engine might serve and sends its own provider the ones the router declines
(README.md Section 6.2). The router calls no provider. The route comes down to
three things:

- **First-token latency.** The cutoff needs the remote route's first-token time for a prompt: what the caller gives with the request, or else the profile's provider line, a fixed latency plus a time per input token, and the provider's margin, which the decline, the caller's dispatch, and the network take before the first token. The router cannot see the provider's cache, so the line counts every token as uncached, which the TTFT budget always allows. If that latency cannot meet a request's TTFT budget, the cutoff falls before the request arrives, and its timer fires at once. If the caller has no remote route for the request, or the provider's stream is slower than the TPOT, the request has no cutoff, and only local service can meet its SLOs.
- **Declines.** When the Router routes a request remote, as it arrives, at its cutoff, or at its latest local start, the server answers its caller 409 at once, with the decision and what is left of the TTFT budget, releases what the engine object held for it, and ends it in the Router as a remote request with no output. A response starts only with its first chunk or its decline, so a decline has a status of its own; until then a watcher on the request sees a client that leaves, and cancels it.
- **Failures.** A failed stream, including an error event inside a stream that began as a success, ends the client's response with the error and frees what the router held for the request.

## 6. Profile and calibration

The profile file is the router's model of its deployment, read once at startup
(README.md Section 5). It holds two kinds of numbers. The SLO and what the
provider section says of the caller's remote route are the operator's. The step model's coefficients, its
margins, and the engine's limits are the engine's, and calibration measures them
(Section 6.1). `profile.py` holds the formulas.

A deployment serves one workload, chat or coding, fixed when its engine launches.
The workload sets the SLO, the sweep calibration runs, and the engine's limits
where they divide its memory, as llama.cpp's slots do: a slot holds the longest
request the engine serves, and a longer one within the model's context is
declined, so the slot size trades the requests it declines against the slots
the memory holds (README.md Section 4.2). Each workload's deployment therefore has
a profile of its own, which calibration will not overwrite with the other's.

- **Step model.** A prefill batch costs an overhead plus, per prompt, work that grows with the tokens it computes and their causal attention, and a decode step an overhead plus work per resident and per attended KV token (`StepModel`).
- **Decode steps by resident count.** The line in the residents is the default. llama.cpp's step is none: its CUDA backend multiplies up to 8 rows with one kind of kernel and more with another, whose cost per row falls as rows are added, so on a DGX Spark a step grows by about 5 ms a resident up to 8, drops at 9, and grows ever more slowly after. For such an engine (`Engine.decode_by_rows`) calibration measures the step at each resident count of a grid, and the step model reads a step off those points, on a line between two, with the same cost per attended KV token (`StepModel.decode_rows_ms`). A step can then shorten as a resident joins, so a planned step is the longest of at most its residents (`StepModel.decode_bound_ms`): a resident that ends never lengthens a step a plan counted on, as certified commitment's plans assume. A pass that also prefills always runs the batched kernels, so the mixed decode cost stays a line.
- **Mixed passes.** On an engine that mixes, a batch prefills in passes that each decode every resident once and fill the rest of the chunk with prompt pieces as the engine gives them room, and a prompt's pieces together cost what a prefill of it alone does. A resident that ends hands its decode row to the prompts, which can make a later pass end later or let the engine run a decode step in a pass's place, so each pass is checked at its planned end plus a bound on what such residents can add (`Profile.block`).
- **Margins.** A planned prefill batch or decode step lasts the step model's duration plus the profile's margin, which covers dispatch lag and timing noise; mixing, a batch adds the prefill margin once and each of its passes the mixed margin, or the decode margin where its decode rows cost a decode step. A certificate is conservative by those margins.
- **Contract check.** At startup the settings README.md Section 4 lists are read back and checked, and the tokenizer is probed (Section 2.2); while serving, the load snapshot is checked against the state (Section 2.1).

### 6.1. Calibration

`python -m llm_nimbus.server.calibrate` times static batches on the engine the router
fronts, and on an engine that mixes, probe prompts that prefill beside decoding
residents, all at the router through the completions endpoint it serves with, so
the fitted intercepts hold the dispatch lag. Each run starts from an empty cache,
so its prompts' KV follows that of the requests decoding beside them: on
llama.cpp, a prompt in a mixed pass pays for the KV of the requests beside it
only as far as theirs comes first in the pool, which the router cannot see, so
plans must hold for the costlier case. It fits the step model by
nonnegative least squares on relative error, on llama.cpp the decode step also at
each resident count of a grid, which it runs with prompts of a usual length, sets each margin at the 95th
percentile of its residuals, each case predicted by a fit that left it out, the
decode margin over the steps it predicts within the TPOT, since a plan keeps a
response on pace through a longer step only on slack that faster ones left, and
writes the profile only if holdout cases off the sweep's grid validate the fit.
The method lives in the library, `llm_nimbus/calibrate.py`, whose module docstring gives it step by step; the server's `calibrate.py` hands it the engine adapter and the upstream the router serves with, and
README.md Section 5.1 says how to run it.

## 7. Tests

The suites run without a GPU or a network (README.md Section 7). The Router and the policies run on scripted events under a virtual
clock, in the library's suites (`tests/core/`), and fakes stand in for
everything else: the library's `engine_model.py` is an engine of either kind
modeled on the profile's step model, `llama_server.py` a fake llama-server on a
virtual clock, with its slots, passes in slot order, prompt reuse, and
checkpoints, and `tests/server/fixtures.py` mock transports and a service wired to a mock
engine, on the library's small profile. Each `test_*.py` file's
docstring says what its suite covers.
