"""The Router: the queue, the clock, the state, and the event loop, with no I/O.

Events come in with timestamps, actions go out with due times. A host feeds it
through the delivery layer (delivery.py); scripted events drive it in tests. At
each event the Router hands the policy a snapshot of its state, applies the
actions that come back, and tells its caller what to send where. An arrival the
engine's context cannot hold goes to the provider at once, before the policy
sees it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from llm_nimbus.profile import Profile

Route = Literal["local", "remote"]
TimerKind = Literal["cutoff", "latest_local"]


# Events, from the I/O layer to the Router -----------------------------------------


@dataclass(frozen=True, slots=True)
class Arrival:
    """A client request, tokenized, with its session, the output limit the router
    plans with, and the prefix of its prompt the engine holds. Its deadline counts
    from received_ms, when the router received it, before tokenizing it, or from
    now_ms, when it is admitted, if not given. output_limit is the client's own
    limit, a sim request's exact length included, which the engine's context must
    hold even where the router plans without it; max_new_tokens if not given.
    remote_ttft_ms is the first-token latency of the remote route the host would
    send it to, the profile's provider line if not given, and inf where the host
    has no remote route for it, which leaves it without a cutoff."""

    now_ms: float
    request_id: str
    prompt_tokens: int
    session_id: str | None = None
    max_new_tokens: int | None = None
    cached_tokens: int = 0
    received_ms: float | None = None
    output_limit: int | None = None
    remote_ttft_ms: float | None = None


@dataclass(frozen=True, slots=True)
class FirstToken:
    now_ms: float
    request_id: str
    route: Route = "local"


@dataclass(frozen=True, slots=True)
class Step:
    """Decode tokens since the last boundary: each resident appears once for every
    token it produced."""

    now_ms: float
    advanced: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Completion:
    now_ms: float
    request_id: str
    output_tokens: int
    route: Route = "local"


@dataclass(frozen=True, slots=True)
class Timer:
    now_ms: float
    request_id: str
    kind: TimerKind


@dataclass(frozen=True, slots=True)
class Cancel:
    """The client left: whatever the request was doing stops now."""

    now_ms: float
    request_id: str


@dataclass(frozen=True, slots=True)
class CacheLost:
    """A waiting request's cached prefix shrank to cached_tokens, since the engine
    gave the place that held it to another request or evicted it: its prefill
    computes the rest of the prompt."""

    now_ms: float
    request_id: str
    cached_tokens: int = 0


Event = Arrival | FirstToken | Step | Completion | Timer | Cancel | CacheLost


# Actions, from the policy to the Router, and intents, from the Router to the I/O layer


@dataclass(frozen=True, slots=True)
class Dispatch:
    request_ids: tuple[str, ...]
    route: Route


@dataclass(frozen=True, slots=True)
class Mark:
    """Flag a waiting request as a commitment, for the telemetry; no I/O follows."""

    request_id: str


Action = Dispatch | Mark


@dataclass(frozen=True, slots=True)
class SetTimer:
    at_ms: float
    request_id: str
    kind: TimerKind


Intent = Dispatch | SetTimer


# State ------------------------------------------------------------------------------


@dataclass(slots=True)
class RequestState:
    """What the Router knows about one request, from its arrival until its telemetry
    is written. Policies read these records through the snapshot and never write
    them."""

    request_id: str
    session_id: str | None
    arrival_ms: float
    prompt_tokens: int
    cached_tokens: int
    allowance: int
    ttft_deadline_ms: float
    cutoff_ms: float
    latest_local_ms: float
    status: Literal["waiting", "dispatched", "resident", "remote", "done"] = "waiting"
    route: Route | None = None
    dispatch_ms: float = math.inf
    first_token_ms: float = math.inf
    generated: int = 0
    completion_ms: float = math.inf
    output_tokens: int = 0
    committed: bool = False
    # Whether the engine's context cannot hold it, so it went to the provider as it
    # arrived, before the policy saw it.
    over_context: bool = False
    # The decode steps the engine had run when the first token came.
    decodes_at_first: int = 0

    @property
    def kv_reserved(self) -> int:
        """Prompt plus the output allowance, or more once the output outgrows it."""
        return self.prompt_tokens + max(self.allowance, self.generated)

    @property
    def kv_in_use(self) -> int:
        return self.prompt_tokens - 1 + self.generated


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What the policy sees at an event: the clock, the GPU's timeline, KV, and the
    requests by status."""

    now_ms: float
    gpu_free_ms: float
    residents: tuple[RequestState, ...]
    # Dispatched locally, no first token yet: residents-to-be at gpu_free_ms.
    in_flight: tuple[RequestState, ...]
    # When the decode step in flight started, None while prefilling or idle.
    decode_started_ms: float | None
    waiting: tuple[RequestState, ...]
    kv_reserved: int
    kv_in_use: int
    kv_capacity: int
    # Decode steps the engine has run, counted from tokens.
    decodes: int
    # On a mixed engine, the tokens each resident the batch in flight found has
    # once its passes end, as predicted at its dispatch; empty otherwise.
    block_end_counts: dict[str, int]
    # The decode count when the latest local batch's last first token came, from
    # every member, those that completed with it included; None while it prefills
    # or before any batch.
    batch_end_decodes: int | None

    @property
    def in_flight_ids(self) -> tuple[str, ...]:
        return tuple(r.request_id for r in self.in_flight)


# The Router -------------------------------------------------------------------------


class Policy:
    """A policy answers each event with actions; subclasses hold their own state."""

    def __init__(self, profile: Profile) -> None:
        self.profile = profile

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        raise NotImplementedError


class Router:
    """Owns the requests, the timers, and the state; policy-agnostic."""

    def __init__(self, profile: Profile, policy: Policy) -> None:
        self.profile = profile
        self.policy = policy
        self.requests: dict[str, RequestState] = {}
        # Requests completed on either route.
        self.completed = 0
        # Decode steps the engine has run, as its tokens show: a resident's latest
        # token comes from the steps run when its first token came, plus one per
        # token since.
        self.decodes = 0
        self.gpu_free_ms = 0.0
        self.now_ms = 0.0
        self.decode_started_ms: float | None = None
        self.boundary_ms: float | None = None
        self.block_end_counts: dict[str, int] = {}
        self.batch_end_decodes: int | None = None
        # Requests whose first token the boundary being applied carries.
        self.firsts: set[str] = set()

    # Events ---------------------------------------------------------------------

    def handle(self, event: Event) -> list[Intent]:
        """Apply an event to the state, ask the policy, and return what to do."""
        return self.handle_batch([event])

    def handle_batch(self, events: list[Event]) -> list[Intent]:
        """Apply the events of one boundary, a step's tokens and the completions
        it ends with, then ask the policy once, with the last event."""
        intents: list[Intent] = []
        if not events:
            return intents
        self.boundary_ms = None
        self.firsts = set()
        for event in events:
            self.now_ms = max(self.now_ms, event.now_ms)
            if isinstance(event, Arrival):
                intents.extend(self._admit(event))
            elif isinstance(event, FirstToken):
                self._first_token(event)
            elif isinstance(event, Step):
                self._step(event)
            elif isinstance(event, Completion):
                self._complete(event)
            elif isinstance(event, Cancel):
                self._cancel(event)
            elif isinstance(event, CacheLost):
                intents.extend(self._lose_cache(event))
            elif isinstance(event, Timer):
                # A timer matters only while the request waits or has no first token.
                state = self.requests.get(event.request_id)
                if state is None or state.status not in ("waiting", "dispatched"):
                    return intents
        last = events[-1]
        # An arrival the engine cannot hold is already the provider's.
        if not (
            isinstance(last, Arrival) and self.requests[last.request_id].over_context
        ):
            for action in self.policy.on_event(last, self.snapshot()):
                intents.extend(self._apply(action))
        if self.boundary_ms is not None:
            self._decode_resumes(self.boundary_ms)
        return intents

    def _admit(self, event: Arrival) -> list[Intent]:
        """Set the request's deadline, its cutoff, the last moment the remote route
        can still meet the deadline, its margin for the router's dispatch and the
        network included, and its latest local start, the deadline less its own
        prefill. The remote route's first-token latency is the host's, where it
        gives one, and otherwise the profile's provider line. A request the remote
        route cannot serve on time even at once has its cutoff before it arrives,
        so its timer fires now, after the arrival itself is decided. One with no
        remote route at all, a host that gives inf or a provider streaming slower
        than the TPOT, has no cutoff. A request the engine's context cannot hold
        (Profile.holds) goes to the provider now, whatever the policy."""
        profile = self.profile
        prompt = event.prompt_tokens
        received_ms = event.now_ms if event.received_ms is None else event.received_ms
        budget_ms = profile.slo.ttft_budget_ms(prompt)
        deadline = received_ms + budget_ms
        remote_ms = (
            profile.provider.ttft_ms(prompt)
            if event.remote_ttft_ms is None
            else event.remote_ttft_ms
        )
        cutoff = (
            deadline - remote_ms - profile.provider.margin_ms
            if profile.provider.meets_tpot(profile.slo) and math.isfinite(remote_ms)
            else math.inf
        )
        latest_local = deadline - profile.prefill_ms([(prompt, event.cached_tokens)])
        limit = event.max_new_tokens
        state = RequestState(
            request_id=event.request_id,
            session_id=event.session_id,
            arrival_ms=received_ms,
            prompt_tokens=prompt,
            cached_tokens=event.cached_tokens,
            allowance=profile.slo.output_allowance(
                prompt, profile.context_tokens, limit
            ),
            ttft_deadline_ms=deadline,
            cutoff_ms=cutoff,
            latest_local_ms=latest_local,
        )
        self.requests[event.request_id] = state
        if not profile.holds(
            prompt, limit if event.output_limit is None else event.output_limit
        ):
            state.over_context = True
            return self._apply(Dispatch((event.request_id,), "remote"))
        intents: list[Intent] = []
        if math.isfinite(cutoff):
            intents.append(SetTimer(cutoff, event.request_id, "cutoff"))
        intents.append(SetTimer(latest_local, event.request_id, "latest_local"))
        return intents

    def _first_token(self, event: FirstToken) -> None:
        state = self.requests.get(event.request_id)
        if state is None:
            return
        state.first_token_ms = event.now_ms
        state.generated = 1
        if state.status == "dispatched":
            # A boundary's first tokens come before its decode tokens, so the decode
            # steps counted so far ran before this token's pass. On a mixed engine
            # that pass is a decode step too when requests already running decoded
            # in it.
            decoded = self.profile.mixes and any(
                s.status == "resident" and s.request_id not in self.firsts
                for s in self.requests.values()
            )
            state.status = "resident"
            state.decodes_at_first = self.decodes + int(decoded)
            self.batch_end_decodes = max(
                self.batch_end_decodes or 0, state.decodes_at_first
            )
            self.firsts.add(state.request_id)
            if any(s.status == "dispatched" for s in self.requests.values()):
                # The batch still prefills other members: it ends when predicted.
                self.gpu_free_ms = max(self.gpu_free_ms, event.now_ms)
            else:
                # Its last first token: the batch's passes have ended, however
                # much sooner than predicted, so the GPU is free from now. Keeping
                # the prediction would start the next batch's booking late, and a
                # run of batches would push the booked timeline ever further past
                # the clock, until no request arriving beside one could be planned
                # within its deadline.
                self.gpu_free_ms = event.now_ms
            self._at_boundary(event.now_ms)

    def _step(self, event: Step) -> None:
        for request_id in event.advanced:
            state = self.requests.get(request_id)
            # A boundary's completions come before its step, so a resident that
            # ended with this step is done already, though its last token still
            # counts the step the engine ran.
            if state is not None and (
                state.status == "resident"
                or (state.status == "done" and state.route == "local")
            ):
                state.generated += 1
                self.decodes = max(
                    self.decodes, state.decodes_at_first + state.generated - 1
                )
        self.gpu_free_ms = max(self.gpu_free_ms, event.now_ms)
        self._at_boundary(event.now_ms)

    def _at_boundary(self, now_ms: float) -> None:
        """A step or a prefill ended: the GPU is free until the policy has decided,
        and the decode step that follows starts after that."""
        self.decode_started_ms = None
        self.boundary_ms = now_ms

    def _decode_resumes(self, now_ms: float) -> None:
        """After a boundary with no prefill in flight, the engine decodes its
        residents from now, if it has any."""
        in_flight = any(st.status == "dispatched" for st in self.requests.values())
        residents = any(st.status == "resident" for st in self.requests.values())
        self.decode_started_ms = now_ms if residents and not in_flight else None

    def _complete(self, event: Completion) -> None:
        state = self.requests.get(event.request_id)
        if state is None:
            return
        state.completion_ms = event.now_ms
        state.output_tokens = event.output_tokens
        state.status = "done"
        if state.route == "local":
            self._at_boundary(event.now_ms)
        self.completed += 1

    def _cancel(self, event: Cancel) -> None:
        """End a request whose client left: a resident or an in-flight request
        frees the GPU, which is a boundary; a waiting one simply leaves the queue."""
        state = self.requests.get(event.request_id)
        if state is None or state.status == "done":
            return
        local = state.status in ("dispatched", "resident")
        state.status = "done"
        state.completion_ms = event.now_ms
        state.output_tokens = state.generated
        if local:
            self._at_boundary(event.now_ms)

    def _lose_cache(self, event: CacheLost) -> list[Intent]:
        """A waiting request now prefills more of its prompt, so its latest local
        start comes earlier, and its timer with it."""
        state = self.requests.get(event.request_id)
        if (
            state is None
            or state.status != "waiting"
            or event.cached_tokens >= state.cached_tokens
        ):
            return []
        state.cached_tokens = event.cached_tokens
        state.latest_local_ms = state.ttft_deadline_ms - self.profile.prefill_ms(
            [(state.prompt_tokens, state.cached_tokens)]
        )
        return [SetTimer(state.latest_local_ms, state.request_id, "latest_local")]

    def release(self, request_id: str) -> None:
        """Forget a finished request once its telemetry is written, so the state
        holds only requests in progress."""
        state = self.requests.get(request_id)
        if state is not None and state.status == "done":
            del self.requests[request_id]

    # Actions --------------------------------------------------------------------

    def _apply(self, action: Action) -> list[Intent]:
        if isinstance(action, Dispatch):
            for request_id in action.request_ids:
                state = self.requests[request_id]
                if state.status != "waiting":
                    raise ValueError(f"{request_id} is {state.status}, not waiting")
                state.status = "dispatched" if action.route == "local" else "remote"
                state.route = action.route
                state.dispatch_ms = self.now_ms
            if action.route == "local":
                self._book(action.request_ids)
            return [action]
        if isinstance(action, Mark):
            self.requests[action.request_id].committed = True
            return []
        raise TypeError(f"unknown action {action!r}")

    def _book(self, request_ids: tuple[str, ...]) -> None:
        """Book a local batch's prefill on the GPU: while the engine decodes
        residents and runs no other batch, it starts after the decode steps the
        engine has ahead of the router (Profile.steps_ahead), counted from now at a
        boundary or from when the step in flight began, and it ends when the
        engine's passes predict (Profile.block); on a mixed engine they give each
        resident a token apiece."""
        residents = [s for s in self.requests.values() if s.status == "resident"]
        batch = [
            (self.requests[i].prompt_tokens, self.requests[i].cached_tokens)
            for i in request_ids
        ]
        start_ms = max(self.gpu_free_ms, self.now_ms)
        others = any(
            s.status == "dispatched" and s.request_id not in request_ids
            for s in self.requests.values()
        )
        ahead = self.profile.steps_ahead if residents and not others else 0
        if ahead:
            began_ms = (
                self.now_ms
                if self.decode_started_ms is None
                else self.decode_started_ms
            )
            start_ms = max(
                start_ms,
                began_ms
                + self.profile.decode_steps_ms(
                    ((s.prompt_tokens, s.generated) for s in residents), ahead
                ),
            )
        # Residents may end in the steps ahead, before the batch starts.
        passes = self.profile.block(
            [(s.prompt_tokens, s.generated + ahead) for s in residents],
            batch,
            planned=bool(ahead),
        )
        end_ms = passes[-1].end_ms if passes else 0.0
        if math.isinf(end_ms):
            # The passes cannot place the batch; book a whole prefill instead.
            end_ms, passes = self.profile.prefill_ms(batch), []
        self.gpu_free_ms = start_ms + end_ms
        self.decode_started_ms = None
        self.batch_end_decodes = None
        self.block_end_counts = (
            {s.request_id: s.generated + ahead + len(passes) for s in residents}
            if self.profile.mixes
            else {}
        )

    # Snapshot -------------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        states = list(self.requests.values())
        residents = tuple(s for s in states if s.status == "resident")
        in_flight = tuple(s for s in states if s.status == "dispatched")
        return Snapshot(
            now_ms=self.now_ms,
            gpu_free_ms=max(self.gpu_free_ms, self.now_ms),
            residents=residents,
            in_flight=in_flight,
            decode_started_ms=self.decode_started_ms,
            waiting=tuple(s for s in states if s.status == "waiting"),
            kv_reserved=sum(s.kv_reserved for s in (*residents, *in_flight)),
            kv_in_use=sum(s.kv_in_use for s in residents)
            + sum(s.prompt_tokens for s in in_flight),
            kv_capacity=self.profile.kv_capacity_tokens,
            decodes=self.decodes,
            block_end_counts=dict(self.block_end_counts) if in_flight else {},
            batch_end_decodes=None if in_flight else self.batch_end_decodes,
        )
