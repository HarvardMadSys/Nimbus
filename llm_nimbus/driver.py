"""The driver: the delivery layer on an asyncio event loop, for a host that does
its own I/O.

Delivery (delivery.py) keeps the rules the Router counts on, its timers and its
boundaries, and reads no clock. Nimbus reads the event loop's clock for it and
wakes it with one timer handle, set to when it next needs a call. What is due at
a wake is delivered one item at a time, each one's dispatches written before the
next decides, as when each timer had a handle of its own; what is set meanwhile,
already due or not, waits for the next wake, which the loop runs after the
callbacks already queued, as a handle set then would.

The host does everything else. It hands the driver each event that waits for no
boundary (arrive, cancel, cache_lost, remote_first_token, remote_complete),
reports a local stream's tokens and end, and settles each request once it has
ended, which releases it. It sets the event loop the driver schedules on, and
the driver calls it back, through the callbacks it gives:

- on_dispatch, for each request the Router routes, at once and in the Router's
  order, so the host can write the request before the loop runs anything else;
- on_applied, once after each set of intents is applied;
- on_settled, once a boundary's intents are applied, with the requests that
  completed in it.

Or a host takes each request as a Lease, an async context that admits it, waits
for its route, and settles it as the block ends, a turn of the loop later than a
callback would write a request the Router routes at a timer or a boundary.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Self

from llm_nimbus.delivery import Delivery, Summary
from llm_nimbus.profile import Profile
from llm_nimbus.router import (
    Dispatch,
    Intent,
    Policy,
    RequestState,
    Route,
    Router,
    Snapshot,
)


class Nimbus:
    """One engine's Router and policy, with their timers and boundaries, on an
    asyncio event loop."""

    def __init__(
        self,
        profile: Profile,
        policy: str | Policy,
        *,
        on_dispatch: Callable[[str, Route], None] | None = None,
        on_applied: Callable[[], None] | None = None,
        on_settled: Callable[[list[str]], None] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        step_window_ms: float | None = None,
    ) -> None:
        self.delivery = Delivery(profile, policy, step_window_ms=step_window_ms)
        self.on_dispatch = on_dispatch
        self.on_applied = on_applied
        self.on_settled = on_settled
        self._loop = loop
        # The requests taken as leases, which the callbacks leave to them.
        self.leases: dict[str, Lease] = {}
        # The handle that wakes the delivery layer and the time it is set for; none
        # is set while a wake delivers, or once the host has closed the driver.
        self.wake_handle: asyncio.TimerHandle | None = None
        self.wake_ms: float | None = None
        self.waking = False
        self.closed = False

    # The Router, the event loop, and the boundary window ----------------------------

    @property
    def router(self) -> Router:
        return self.delivery.router

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop

    @loop.setter
    def loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._cancel_wake()
        self._loop = loop
        self._arm()

    @property
    def step_window_ms(self) -> float:
        return self.delivery.step_window_ms

    @step_window_ms.setter
    def step_window_ms(self, window_ms: float) -> None:
        self.delivery.step_window_ms = window_ms

    def now_ms(self) -> float:
        return self.loop.time() * 1_000.0

    # Events that wait for no boundary ---------------------------------------------

    def arrive(
        self,
        request_id: str,
        prompt_tokens: int,
        *,
        session_id: str | None = None,
        max_new_tokens: int | None = None,
        cached_tokens: int = 0,
        received_ms: float | None = None,
        output_limit: int | None = None,
        remote_ttft_ms: float | None = None,
        now_ms: float | None = None,
    ) -> None:
        """Admit a request (Delivery.arrive), as of now_ms, the loop's clock when
        given, or now."""
        dispatches = self.delivery.arrive(
            self.now_ms() if now_ms is None else now_ms,
            request_id,
            prompt_tokens,
            session_id=session_id,
            max_new_tokens=max_new_tokens,
            cached_tokens=cached_tokens,
            received_ms=received_ms,
            output_limit=output_limit,
            remote_ttft_ms=remote_ttft_ms,
        )
        self._write(dispatches)
        self._arm()

    def cancel(self, request_id: str, *, observed_ms: float | None = None) -> None:
        """The client left or the stream failed; a request the Router does not hold
        is left alone."""
        if request_id in self.requests:
            self._write(
                self.delivery.cancel(self.now_ms(), request_id, observed_ms=observed_ms)
            )
            self._arm()

    def cache_lost(self, request_id: str, cached_tokens: int = 0) -> None:
        """A waiting request's cached prefix shrank to cached_tokens."""
        self._write(self.delivery.cache_lost(self.now_ms(), request_id, cached_tokens))
        self._arm()

    def remote_first_token(self, request_id: str) -> None:
        """A remote stream's first token is relayed to its client."""
        self._write(self.delivery.remote_first_token(self.now_ms(), request_id))
        self._arm()

    def remote_complete(self, request_id: str, output_tokens: int) -> None:
        """A remote stream ended, having produced output_tokens."""
        dispatches = self.delivery.remote_complete(
            self.now_ms(), request_id, output_tokens
        )
        self._write(dispatches)
        self._arm()

    def lease(self, request_id: str, prompt_tokens: int, **fields: Any) -> Lease:
        """A request as an async context (Lease); fields are arrive's."""
        return Lease(self, request_id, prompt_tokens, fields)

    # Requests ---------------------------------------------------------------------

    @property
    def requests(self) -> Mapping[str, RequestState]:
        """The requests the Router holds, to read and never to write."""
        return self.delivery.requests

    def snapshot(self) -> Snapshot:
        return self.delivery.snapshot()

    @property
    def completed(self) -> int:
        """The requests completed on either route."""
        return self.delivery.completed

    def decision(self, request_id: str) -> str:
        """Why the request took its route (Delivery.decision)."""
        return self.delivery.decision(request_id)

    def settle(
        self,
        request_id: str,
        token_ms: list[float] | None = None,
        *,
        ended: str | None = None,
    ) -> Summary:
        """The summary of a request that has ended, and its release
        (Delivery.settle)."""
        summary = self.delivery.settle(request_id, token_ms, ended=ended)
        self._arm()
        return summary

    # Intents ----------------------------------------------------------------------

    def apply(self, intents: list[Intent]) -> None:
        """Keep each timer, pass each dispatch on to the host, in order, and tell
        the host once all are applied."""
        self._write(self.delivery.apply(intents))
        self._arm()

    # Streams ----------------------------------------------------------------------

    def tokens(
        self,
        request_id: str,
        count: int,
        *,
        observed_ms: float | None = None,
        last_ms: float | None = None,
    ) -> list[float]:
        """Report a local chunk and return the stream's times (Delivery.tokens)."""
        now_ms = self.now_ms()
        times = self.delivery.tokens(
            now_ms, request_id, count, observed_ms=observed_ms, last_ms=last_ms
        )
        boundary = self.delivery.boundary
        if (
            not self.waking
            and not self.closed
            and boundary is not None
            and boundary[0] <= now_ms
        ):
            # A delayed first report has already spent its gathering window;
            # deliver through poll() so any earlier due timers fire first.
            self._deliver(now_ms)
        else:
            self._arm()
        return times

    def first_relayed(self, request_id: str) -> None:
        """A remote stream's first token is relayed to its client."""
        self.delivery.first_relayed(request_id)
        self._arm()

    def complete(
        self, request_id: str, output_tokens: int, *, observed_ms: float | None = None
    ) -> None:
        """A local stream ended, having produced output_tokens."""
        self.delivery.complete(
            self.now_ms(), request_id, output_tokens, observed_ms=observed_ms
        )
        self._arm()

    def flush(self) -> None:
        """Deliver the gathered boundary at the loop's time, leaving timers alone."""
        delivered = self.delivery.flush(self.now_ms())
        if delivered is not None:
            self._write(delivered.dispatches, delivered.settled)
        self._arm()

    def release(self, request_id: str) -> None:
        """Forget a finished request once the host is done with it."""
        self.delivery.release(request_id)
        self._arm()

    def close(self) -> None:
        """Wake no more, as the host stops."""
        self.closed = True
        self._cancel_wake()

    # Waking -----------------------------------------------------------------------

    def _write(
        self,
        dispatches: Sequence[Dispatch],
        settled: Sequence[str] | None = None,
    ) -> None:
        for dispatch in dispatches:
            for request_id in dispatch.request_ids:
                lease = self.leases.get(request_id)
                if lease is not None:
                    lease._routed(dispatch.route)
                elif self.on_dispatch is not None:
                    self.on_dispatch(request_id, dispatch.route)
        if self.on_applied is not None:
            self.on_applied()
        if settled is not None:
            mine = [r for r in settled if r in self.leases]
            others = [r for r in settled if r not in self.leases]
            for request_id in mine:
                self.leases[request_id]._settle()
            if self.on_settled is not None:
                self.on_settled(others)

    def _deliver(self, due_ms: float) -> None:
        self._cancel_wake()
        set_by = self.delivery.sequence
        self.waking = True
        try:
            while True:
                delivered = self.delivery.poll(self.now_ms(), due_ms, set_by=set_by)
                if delivered is None:
                    break
                self._write(delivered.dispatches, delivered.settled)
        finally:
            self.waking = False
        self._arm()

    def _wake(self) -> None:
        """Deliver what is due by now or by the time the handle was set for, which
        the loop may run a clock resolution early."""
        due_ms = (
            self.now_ms() if self.wake_ms is None else max(self.wake_ms, self.now_ms())
        )
        self._deliver(due_ms)

    def _arm(self) -> None:
        """Set the handle to the delivery layer's next wake-up time."""
        if self.waking or self.closed or self._loop is None:
            return
        wake_ms = self.delivery.next_wake_ms()
        if wake_ms == self.wake_ms and self.wake_handle is not None:
            return
        self._cancel_wake()
        if wake_ms is None or math.isinf(wake_ms):
            return
        self.wake_ms = wake_ms
        self.wake_handle = self._loop.call_at(wake_ms / 1_000.0, self._wake)

    def _cancel_wake(self) -> None:
        if self.wake_handle is not None:
            self.wake_handle.cancel()
        self.wake_handle = self.wake_ms = None


class Lease:
    """One request through Nimbus as an async context (Nimbus.lease): entering
    admits it and waits for its route, the block serves it and reports its
    tokens, and leaving settles it.

    A request routed as it arrives enters without yielding to the event loop; one
    held enters once the Router routes it, at a timer or a boundary, a turn of the
    loop later than a callback would write it. The route is final. Leaving the
    block settles a local request once the boundary with its completion is
    delivered and a remote one at once, with the tokens reported, or the count
    done() gives. Leaving on an exception settles it as failed, and on a
    cancellation, while it waits for its route too, as cancelled, and the
    exception goes on. Either way the request is released, and summary holds
    it."""

    def __init__(
        self, nimbus: Nimbus, request_id: str, prompt_tokens: int, fields: dict
    ) -> None:
        self.nimbus = nimbus
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.fields = fields
        self.route: Route | None = None
        self.decision: str | None = None
        self.summary: Summary | None = None
        # When each token came, and the route's own count of them, if it gives one.
        self.token_ms: list[float] = []
        self.output_tokens: int | None = None
        self.routed: asyncio.Future | None = None
        self.ended: asyncio.Future | None = None

    async def __aenter__(self) -> Self:
        nimbus, request_id = self.nimbus, self.request_id
        if request_id in nimbus.leases:
            raise ValueError(f"request {request_id!r} is still held; release it first")
        loop = asyncio.get_running_loop()
        self.routed, self.ended = loop.create_future(), loop.create_future()
        nimbus.leases[request_id] = self
        try:
            nimbus.arrive(request_id, self.prompt_tokens, **self.fields)
        except BaseException:
            del nimbus.leases[request_id]
            raise
        try:
            # Done already for a request routed as it arrived.
            self.route = await self.routed
        except BaseException:
            self._end("cancelled")
            raise
        self.decision = nimbus.decision(request_id)
        return self

    def tokens(self, count: int = 1) -> None:
        """The route's stream carried count tokens."""
        if count <= 0:
            return
        now_ms = self.nimbus.now_ms()
        if self.route == "local":
            self.token_ms = self.nimbus.tokens(
                self.request_id, count, observed_ms=now_ms
            )
            return
        if not self.token_ms:
            self.nimbus.remote_first_token(self.request_id)
        self.token_ms.extend([now_ms] * count)

    def done(self, output_tokens: int) -> None:
        """The route's own count of the output, which the summary takes over the
        tokens reported."""
        self.output_tokens = output_tokens

    async def __aexit__(self, kind, error, traceback) -> None:
        if kind is not None:
            cancelled = issubclass(kind, asyncio.CancelledError)
            self._end("cancelled" if cancelled else "failed")
            return
        output = (
            len(self.token_ms) if self.output_tokens is None else self.output_tokens
        )
        if self.route == "remote":
            self.nimbus.remote_complete(self.request_id, output)
            self._settle()
            return
        self.nimbus.complete(self.request_id, output)
        # Settled when the boundary with its completion is delivered, waited on or
        # not.
        await asyncio.shield(self.ended)

    def _routed(self, route: Route) -> None:
        if not self.routed.done():
            self.routed.set_result(route)

    def _end(self, ended: str) -> None:
        """Cancel the request, and settle it as ended."""
        if self.request_id in self.nimbus.requests:
            self.nimbus.cancel(self.request_id)
            self._settle(ended)
        else:
            self.nimbus.leases.pop(self.request_id, None)

    def _settle(self, ended: str | None = None) -> None:
        nimbus = self.nimbus
        self.summary = nimbus.settle(self.request_id, self.token_ms, ended=ended)
        nimbus.leases.pop(self.request_id, None)
        if not self.ended.done():
            self.ended.set_result(None)
