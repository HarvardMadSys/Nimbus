"""The delivery layer: the Router with its timers and boundaries, on its caller's
clock, with no event loop.

The Router consumes timestamped events and returns what to send where and when.
It reads no clock and checks nothing about the order its events come in, so this
layer keeps the rules it counts on:

- Tokens that a local stream produces within a quarter of the shortest decode
  step the profile predicts form one boundary, so the policy decides about once
  a step.
- A boundary reaches the Router as one batch, in a fixed order: first tokens,
  then completions, then one Step that names each resident once for every token
  it produced. The Router counts the engine's decode steps from that order. The
  events carry the time the boundary is delivered. A resident's pace counts
  from the first token's observation, even when its report arrived later.
- A chunk may carry several tokens. A response's first is its first token, and
  the rest count toward the Step. A report of no tokens counts for nothing.
- A request has at most one pending timer of each kind, and a later SetTimer
  replaces it. A request's timers end once its first token is relayed, since its
  client then has output that no other route may follow, and once the Router
  releases it.
- Timers and boundaries due at the same instant are delivered in the order they
  were set.

Its caller hands it each event that waits for no boundary (arrive, cancel,
cache_lost, remote_first_token, remote_complete), reports a local stream's
tokens and end, and settles each request once it has ended, which releases it.
It passes every time, from one monotonic clock, asks when the layer next needs a
call (next_wake_ms), and takes what is due one item at a time (poll), writing
each item's dispatches before it takes the next. Every method that may route a
request returns the dispatches, in the Router's order, for the caller to write
at once. Nimbus in driver.py calls it on an asyncio event loop; the modeled
engine on a scripted clock.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import get_args

from llm_nimbus.policies import make_policy
from llm_nimbus.profile import Profile
from llm_nimbus.router import (
    Arrival,
    CacheLost,
    Cancel,
    Completion,
    Dispatch,
    FirstToken,
    Intent,
    Policy,
    RequestState,
    Route,
    Router,
    SetTimer,
    Snapshot,
    Step,
    Timer,
    TimerKind,
)
from llm_nimbus.scoring import slo_outcome

KINDS: tuple[str, ...] = get_args(TimerKind)


@dataclass(frozen=True, slots=True)
class Delivered:
    """What one item delivered: the dispatches the Router returned, in its order,
    for the host to write at once; and, for a boundary, the local requests that
    completed in it, None for a timer."""

    dispatches: tuple[Dispatch, ...]
    settled: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class Summary:
    """A request once it ended: what the Router knew of it, the decision label
    that says why it took its route, and whether it kept its SLOs, from which a
    host writes its record."""

    request_id: str
    session_id: str | None
    route: Route | None
    decision: str
    arrival_ms: float
    dispatch_ms: float
    first_token_ms: float
    completion_ms: float
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_deadline_ms: float
    cutoff_ms: float
    latest_local_ms: float
    committed: bool
    over_context: bool
    ttft_miss: bool
    tpot_miss: bool
    tpot_overrun_ms: float


class _TimedRouter(Router):
    """Keep the GPU on boundary time and each resident on its stream's clock."""

    def __init__(self, profile: Profile, policy: Policy) -> None:
        super().__init__(profile, policy)
        self.token_ms: dict[str, list[float]] = {}

    def _first_token(self, event: FirstToken) -> None:
        super()._first_token(event)
        # The policy needs the observation in this very batch. Dating the event
        # itself back would also backdate the GPU's next decode.
        state = self.requests.get(event.request_id)
        times = self.token_ms.get(event.request_id)
        if state is not None and times:
            state.first_token_ms = times[0]

    def _cancel(self, event: Cancel) -> None:
        state = self.requests.get(event.request_id)
        if state is None or state.status == "done":
            return
        super()._cancel(event)
        # Account for tokens still in the window without counting another GPU
        # step or delivering the other streams early. Release drops this stream.
        if times := self.token_ms.get(event.request_id):
            state.first_token_ms = times[0]
            state.output_tokens = len(times)


class Delivery:
    """One engine's Router and policy, with their timers and boundaries."""

    def __init__(
        self,
        profile: Profile,
        policy: str | Policy,
        *,
        step_window_ms: float | None = None,
    ) -> None:
        if isinstance(policy, str):
            policy = make_policy(policy, profile)
        self.router = _TimedRouter(profile, policy)
        self.ended_ms: dict[str, float] = {}
        # Tokens arriving within a quarter of the shortest decode step form one
        # boundary, so the policy decides about once a step.
        if step_window_ms is None:
            step_window_ms = profile.step.decode_step_ms(1, 0) / 4
        self.step_window_ms = step_window_ms
        # Each timer and boundary set takes the next number, which orders those
        # due at one instant and tells a caller which were set after a point.
        self.sequence = 0
        # Each pending timer's due time and number, by request and kind; and the
        # timers by due time, where an entry that no longer matches is stale.
        self.timers: dict[tuple[str, str], tuple[float, int]] = {}
        self.heap: list[tuple[float, int, str, str]] = []
        # The boundary being gathered, its due time and number, and what it holds.
        self.boundary: tuple[float, int] | None = None
        self.pending_first: list[str] = []
        self.pending_done: dict[str, int] = {}
        self.pending_advanced: list[str] = []
        # The requests whose first token is relayed, until they are released, and
        # those the Router sent to the provider as they arrived.
        self.relayed: set[str] = set()
        self.at_arrival: set[str] = set()
        # The requests the Router holds, to read and never to write.
        self.requests: Mapping[str, RequestState] = MappingProxyType(
            self.router.requests
        )

    # Events that wait for no boundary ---------------------------------------------

    def arrive(
        self,
        now_ms: float,
        request_id: str,
        prompt_tokens: int,
        *,
        session_id: str | None = None,
        max_new_tokens: int | None = None,
        cached_tokens: int = 0,
        received_ms: float | None = None,
        output_limit: int | None = None,
        remote_ttft_ms: float | None = None,
    ) -> list[Dispatch]:
        """Admit a request, tokenized, as Arrival says: its deadline counts from
        received_ms, or from now_ms if not given, and its cutoff from the remote
        route's first-token latency, remote_ttft_ms, or the profile's provider line
        if not given. An id still held, not released or with tokens not yet
        delivered, is refused."""
        if request_id in self.router.requests or self._gathered(request_id):
            raise ValueError(f"request {request_id!r} is still held; release it first")
        arrival = Arrival(
            now_ms,
            request_id,
            prompt_tokens,
            session_id,
            max_new_tokens,
            cached_tokens,
            received_ms=received_ms,
            output_limit=output_limit,
            remote_ttft_ms=remote_ttft_ms,
        )
        intents = self.router.handle(arrival)
        # Noted before any dispatch is written, which the host may log the label of.
        if self.router.requests[request_id].route == "remote":
            self.at_arrival.add(request_id)
        return self.apply(intents)

    def cancel(
        self, now_ms: float, request_id: str, *, observed_ms: float | None = None
    ) -> list[Dispatch]:
        """The client left or the stream failed: whatever the request was doing
        stops now. A request the Router does not hold is left alone."""
        if request_id not in self.router.requests:
            return []
        self.ended_ms[request_id] = self._observed(now_ms, request_id, observed_ms)
        self.pending_done.pop(request_id, None)
        return self.apply(self.router.handle(Cancel(now_ms, request_id)))

    def cache_lost(
        self, now_ms: float, request_id: str, cached_tokens: int = 0
    ) -> list[Dispatch]:
        """A waiting request's cached prefix shrank to cached_tokens."""
        lost = CacheLost(now_ms, request_id, cached_tokens)
        return self.apply(self.router.handle(lost))

    def remote_first_token(self, now_ms: float, request_id: str) -> list[Dispatch]:
        """A remote stream's first token is relayed to its client."""
        self.first_relayed(request_id)
        first = FirstToken(now_ms, request_id, route="remote")
        return self.apply(self.router.handle(first))

    def remote_complete(
        self, now_ms: float, request_id: str, output_tokens: int
    ) -> list[Dispatch]:
        """A remote stream ended, having produced output_tokens."""
        done = Completion(now_ms, request_id, output_tokens, route="remote")
        return self.apply(self.router.handle(done))

    # Requests ---------------------------------------------------------------------

    def snapshot(self) -> Snapshot:
        return self.router.snapshot()

    @property
    def completed(self) -> int:
        """The requests completed on either route."""
        return self.router.completed

    def decision(self, request_id: str) -> str:
        """Why the request took its route: to the provider past the engine's
        context, as it arrived, at its cutoff, or at its latest local start; or to
        the engine, committed or admitted."""
        state = self.router.requests[request_id]
        if state.route == "remote":
            if state.over_context:
                return "remote_over_context"
            if request_id in self.at_arrival:
                return "remote_at_arrival"
            if math.isfinite(state.cutoff_ms):
                return "remote_at_cutoff"
            return "remote_at_latest_start"
        return "committed" if state.committed else "admitted"

    def settle(
        self,
        request_id: str,
        token_ms: list[float] | None = None,
        *,
        ended: str | None = None,
    ) -> Summary:
        """The summary of a request that has ended, from the times its tokens
        arrived, and its release: a local request once the boundary with its
        completion is delivered (on_settled), any other once the call that ended it
        returns. ended, such as "cancelled" or "failed", stands for the decision
        label. A request that has not ended is refused."""
        state = self.router.requests.get(request_id)
        if state is None or state.status != "done":
            status = "unknown" if state is None else state.status
            raise ValueError(f"request {request_id!r} has not ended: {status}")
        if token_ms is None:
            token_ms = self.router.token_ms.get(request_id, [])
        ttft_miss, tpot_miss, overrun = slo_outcome(
            self.router.profile.slo,
            state.ttft_deadline_ms,
            token_ms,
            state.output_tokens,
        )
        summary = Summary(
            request_id=request_id,
            session_id=state.session_id,
            route=state.route,
            decision=ended if ended is not None else self.decision(request_id),
            arrival_ms=state.arrival_ms,
            dispatch_ms=state.dispatch_ms,
            first_token_ms=state.first_token_ms,
            completion_ms=self.ended_ms.get(request_id, state.completion_ms),
            prompt_tokens=state.prompt_tokens,
            cached_tokens=state.cached_tokens,
            output_tokens=state.output_tokens,
            ttft_deadline_ms=state.ttft_deadline_ms,
            cutoff_ms=state.cutoff_ms,
            latest_local_ms=state.latest_local_ms,
            committed=state.committed,
            over_context=state.over_context,
            ttft_miss=ttft_miss,
            tpot_miss=tpot_miss,
            tpot_overrun_ms=overrun,
        )
        self.release(request_id)
        return summary

    # Intents ----------------------------------------------------------------------

    def apply(self, intents: list[Intent]) -> list[Dispatch]:
        """Keep the intents' timers and return their dispatches, in order, for the
        host to write at once. The Router returns a list's timers before its
        dispatches, so every timer is kept before any dispatch is written."""
        dispatches: list[Dispatch] = []
        for intent in intents:
            if isinstance(intent, Dispatch):
                dispatches.append(intent)
            elif isinstance(intent, SetTimer) and intent.request_id not in self.relayed:
                self.sequence += 1
                self.timers[(intent.request_id, intent.kind)] = (
                    intent.at_ms,
                    self.sequence,
                )
                heapq.heappush(
                    self.heap,
                    (intent.at_ms, self.sequence, intent.request_id, intent.kind),
                )
        return dispatches

    # Streams ----------------------------------------------------------------------

    def _observed(
        self, now_ms: float, request_id: str, observed_ms: float | None
    ) -> float:
        """An observation, no later than receipt and no earlier than the stream."""
        if observed_ms is None:
            return now_ms
        times = self.router.token_ms.get(request_id)
        previous = times[-1] if times else self.requests[request_id].dispatch_ms
        return min(now_ms, max(previous, observed_ms))

    def tokens(
        self,
        now_ms: float,
        request_id: str,
        count: int,
        *,
        observed_ms: float | None = None,
        last_ms: float | None = None,
    ) -> list[float]:
        """Gather a chunk at receipt. Return the stream's observation times,
        spreading a coalesced count over the reported span when given."""
        if count <= 0:
            return self.router.token_ms.get(request_id, [])
        first = self._observed(now_ms, request_id, observed_ms)
        times = self.router.token_ms.setdefault(request_id, [])
        if last_ms is None or count == 1:
            times.extend([first] * count)
        else:
            last = min(now_ms, max(first, last_ms))
            times.extend(first + (last - first) * i / (count - 1) for i in range(count))
        was_first = request_id not in self.relayed
        if was_first:
            self._relay(request_id)
            self.pending_first.append(request_id)
            count -= 1
        self.pending_advanced.extend([request_id] * count)
        due_ms = now_ms if was_first and first + self.step_window_ms <= now_ms else None
        self._gather(now_ms, due_ms=due_ms)
        return times

    def first_relayed(self, request_id: str) -> None:
        """A remote stream's first token is relayed to its client."""
        self._relay(request_id)

    def complete(
        self,
        now_ms: float,
        request_id: str,
        output_tokens: int,
        *,
        observed_ms: float | None = None,
    ) -> None:
        """A local stream ended, having produced output_tokens."""
        self.ended_ms[request_id] = self._observed(now_ms, request_id, observed_ms)
        self.pending_done[request_id] = output_tokens
        self._gather(now_ms)

    def release(self, request_id: str) -> None:
        """Forget a finished request once the host is done with it. Its tokens not
        yet delivered still go with the next boundary, which the Router skips."""
        self.relayed.discard(request_id)
        self.router.release(request_id)
        if request_id not in self.router.requests:
            self.router.token_ms.pop(request_id, None)
            self.ended_ms.pop(request_id, None)
            self._drop_timers(request_id)
            self.at_arrival.discard(request_id)

    # Delivery ---------------------------------------------------------------------

    def next_wake_ms(self) -> float | None:
        """When the earliest timer or the boundary is due, None with neither."""
        timer = self._due_timer(None, None)
        times = [] if timer is None else [timer[0]]
        if self.boundary is not None:
            times.append(self.boundary[0])
        return min(times, default=None)

    def poll(
        self, now_ms: float, due_ms: float | None = None, *, set_by: int | None = None
    ) -> Delivered | None:
        """Deliver the earliest item due by due_ms, or by now_ms if not given: a
        timer, whose event carries now_ms, or the boundary. With set_by, only the
        items whose numbers are at most set_by count, so those set while the host
        delivers wait for its next call. A timer whose request is gone is dropped
        on the way. None once nothing is due."""
        limit = now_ms if due_ms is None else due_ms
        while True:
            timer = self._due_timer(limit, set_by)
            boundary = self.boundary
            boundary_due = (
                boundary is not None
                and boundary[0] <= limit
                and (set_by is None or boundary[1] <= set_by)
            )
            if boundary_due and (timer is None or boundary < timer[:2]):
                return self._deliver_boundary(now_ms)
            if timer is None:
                return None
            _, _, request_id, kind = timer
            del self.timers[(request_id, kind)]
            if request_id in self.relayed or request_id not in self.router.requests:
                continue
            intents = self.router.handle(Timer(now_ms, request_id, kind))
            return Delivered(tuple(self.apply(intents)))

    def flush(self, now_ms: float) -> Delivered | None:
        """Deliver the boundary gathered so far now, whatever its window: for a
        caller that knows a pass has ended. None with no boundary."""
        return None if self.boundary is None else self._deliver_boundary(now_ms)

    # Internals --------------------------------------------------------------------

    def _relay(self, request_id: str) -> None:
        self.relayed.add(request_id)
        self._drop_timers(request_id)

    def _drop_timers(self, request_id: str) -> None:
        for kind in KINDS:
            self.timers.pop((request_id, kind), None)

    def _gathered(self, request_id: str) -> bool:
        """Whether the boundary being gathered holds any of the request's tokens."""
        return (
            request_id in self.pending_first
            or request_id in self.pending_advanced
            or request_id in self.pending_done
        )

    def _gather(self, now_ms: float, *, due_ms: float | None = None) -> None:
        target = now_ms + self.step_window_ms if due_ms is None else due_ms
        if self.boundary is None or target < self.boundary[0]:
            self.sequence += 1
            self.boundary = (target, self.sequence)

    def _due_timer(
        self, limit: float | None, set_by: int | None
    ) -> tuple[float, int, str, str] | None:
        """The earliest pending timer due by limit, any if None, among those
        numbered at most set_by, if given; stale entries leave the heap on the way,
        and later-numbered ones go back."""
        heap, held, found = self.heap, [], None
        while heap:
            at_ms, number, request_id, kind = entry = heap[0]
            if self.timers.get((request_id, kind)) != (at_ms, number):
                heapq.heappop(heap)
            elif limit is not None and at_ms > limit:
                break
            elif set_by is not None and number > set_by:
                held.append(heapq.heappop(heap))
            else:
                found = entry
                break
        for entry in held:
            heapq.heappush(heap, entry)
        return found

    def _deliver_boundary(self, now_ms: float) -> Delivered:
        """One boundary: first tokens, completions, then the step's residents."""
        self.boundary = None
        events: list = [FirstToken(now_ms, i) for i in self.pending_first]
        events.extend(Completion(now_ms, i, n) for i, n in self.pending_done.items())
        if self.pending_advanced:
            events.append(Step(now_ms, tuple(self.pending_advanced)))
        done = tuple(self.pending_done)
        self.pending_first, self.pending_done, self.pending_advanced = [], {}, []
        dispatches = self.apply(self.router.handle_batch(events)) if events else []
        return Delivered(tuple(dispatches), done)
