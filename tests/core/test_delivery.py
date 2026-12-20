"""The delivery layer on a scripted clock, and the driver on a real event loop:
timers that fire, are replaced, and end with a first token or a release;
boundaries, in the order the Router counts steps by; and the requests a host
admits, labels, and settles."""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import replace

from llm_nimbus.delivery import Delivered, Delivery
from llm_nimbus.driver import Nimbus
from llm_nimbus.policies import Eager, Policy
from llm_nimbus.router import (
    Arrival,
    CacheLost,
    Cancel,
    Completion,
    Dispatch,
    FirstToken,
    Mark,
    Step,
    Timer,
)
from tests.fixtures import PROFILE

# A 100-token prompt arriving at 0 ms has its deadline at 500 ms, its cutoff at
# 170 ms, past the provider's 300 ms line and 30 ms margin, and its latest local
# start at 489 ms, before 11 ms of prefill.
CUTOFF_MS = 170.0
LATEST_LOCAL_MS = 489.0
# A 100-token prompt cannot fit alongside the output allowance.
SMALL_KV = replace(PROFILE, kv_capacity_tokens=4_096)


class Heard(Policy):
    """Leaves every request waiting, and keeps the events it is asked about."""

    def __init__(self, profile) -> None:
        super().__init__(profile)
        self.events: list = []

    def on_event(self, event, snapshot) -> list:
        self.events.append(event)
        return []


class HeardEager(Eager):
    """Eager, keeping the events it is asked about."""

    def __init__(self, profile) -> None:
        super().__init__(profile)
        self.events: list = []

    def on_event(self, event, snapshot) -> list:
        self.events.append(event)
        return super().on_event(event, snapshot)


def arrive(delivery: Delivery, now_ms: float, request_id: str, **fields) -> list:
    arrival = Arrival(now_ms, request_id, fields.pop("prompt", 100), **fields)
    return delivery.apply(delivery.router.handle(arrival))


def timers(policy) -> list[tuple[str, str]]:
    return [(e.request_id, e.kind) for e in policy.events if isinstance(e, Timer)]


def batches(delivery: Delivery) -> list[list]:
    """The batches the Router is handed from now on."""
    seen: list[list] = []
    handle_batch = delivery.router.handle_batch

    def keep(events):
        seen.append(list(events))
        return handle_batch(events)

    delivery.router.handle_batch = keep
    return seen


class Timers(unittest.TestCase):
    def test_a_request_still_waiting_goes_remote_at_its_cutoff(self) -> None:
        """Lazy releases "a" to the idle engine and holds "b" behind
        it; "a" stays local past its cutoff, and "b" goes remote at its own."""
        delivery = Delivery(PROFILE, "lazy")
        self.assertEqual(arrive(delivery, 0.0, "a"), [Dispatch(("a",), "local")])
        self.assertEqual(arrive(delivery, 5.0, "b"), [])
        self.assertEqual(delivery.poll(CUTOFF_MS + 4.0), Delivered(()))
        self.assertIsNone(delivery.poll(CUTOFF_MS + 4.0))
        self.assertEqual(
            delivery.poll(CUTOFF_MS + 5.0), Delivered((Dispatch(("b",), "remote"),))
        )

    def test_a_lost_cache_brings_the_latest_local_start_forward(self) -> None:
        """With 900 of 1,000 tokens cached the latest local start is 489 ms; once
        the cache is lost, the whole prompt's prefill moves it to 480 ms, and 489
        ms no longer fires."""
        policy = Heard(PROFILE)
        delivery = Delivery(PROFILE, policy)
        arrive(delivery, 0.0, "a", prompt=1_000, cached_tokens=900)
        delivery.apply(delivery.router.handle(CacheLost(5.0, "a")))
        self.assertEqual(delivery.poll(480.0), Delivered(()))
        self.assertEqual(delivery.poll(480.0), Delivered(()))
        self.assertIsNone(delivery.poll(1_000.0))
        self.assertEqual(timers(policy), [("a", "cutoff"), ("a", "latest_local")])

    def test_a_first_token_ends_the_timers_before_its_boundary(self) -> None:
        """The client has output as soon as the first token is relayed, though the
        Router hears of it only when the boundary is delivered."""
        policy = HeardEager(PROFILE)
        delivery = Delivery(PROFILE, policy, step_window_ms=1_000.0)
        arrive(delivery, 0.0, "a")
        delivery.tokens(10.0, "a", 1)
        self.assertEqual(delivery.next_wake_ms(), 1_010.0)
        self.assertIsNone(delivery.poll(600.0))
        self.assertEqual(timers(policy), [])

    def test_the_next_wake_up_is_the_earliest_item(self) -> None:
        delivery = Delivery(PROFILE, Heard(PROFILE), step_window_ms=2.0)
        self.assertIsNone(delivery.next_wake_ms())
        arrive(delivery, 0.0, "a")
        self.assertEqual(delivery.next_wake_ms(), CUTOFF_MS)
        delivery.poll(CUTOFF_MS)
        self.assertEqual(delivery.next_wake_ms(), LATEST_LOCAL_MS)
        delivery.complete(300.0, "a", 0)
        self.assertEqual(delivery.next_wake_ms(), 302.0)

    def test_a_released_request_keeps_no_timer(self) -> None:
        delivery = Delivery(PROFILE, "eager")
        arrive(delivery, 0.0, "a")
        delivery.apply(delivery.router.handle(Cancel(1.0, "a")))
        self.assertEqual(delivery.next_wake_ms(), CUTOFF_MS)
        delivery.release("a")
        self.assertIsNone(delivery.next_wake_ms())

    def test_timers_due_at_one_instant_fire_in_the_order_set(self) -> None:
        policy = Heard(PROFILE)
        delivery = Delivery(PROFILE, policy)
        arrive(delivery, 0.0, "b")
        arrive(delivery, 0.0, "a")
        while delivery.poll(CUTOFF_MS) is not None:
            pass
        self.assertEqual(timers(policy), [("b", "cutoff"), ("a", "cutoff")])

    def test_items_set_after_a_point_wait_for_the_next_call(self) -> None:
        """A host that delivers what was due when it woke leaves for its next wake
        what is set meanwhile, though due already."""
        policy = Heard(PROFILE)
        delivery = Delivery(PROFILE, policy)
        arrive(delivery, 0.0, "a")
        woke = delivery.sequence
        arrive(delivery, 0.0, "b")
        self.assertEqual(delivery.poll(200.0, set_by=woke), Delivered(()))
        self.assertIsNone(delivery.poll(200.0, set_by=woke))
        self.assertEqual(delivery.poll(200.0), Delivered(()))
        self.assertEqual(timers(policy), [("a", "cutoff"), ("b", "cutoff")])


class Boundaries(unittest.TestCase):
    def test_a_window_of_tokens_is_one_boundary_in_order(self) -> None:
        """First tokens, completions, then one Step naming each resident once per
        token; of a chunk of several tokens, the first is the first token."""
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        for request_id in "abc":
            arrive(delivery, 0.0, request_id, max_new_tokens=100)
        seen = batches(delivery)
        delivery.tokens(10.0, "a", 1)
        delivery.tokens(10.0, "b", 1)
        self.assertEqual(delivery.poll(12.0), Delivered((), ()))
        delivery.tokens(20.0, "c", 2)
        delivery.tokens(20.5, "a", 1)
        delivery.complete(21.0, "b", 1)
        self.assertIsNone(delivery.poll(21.9))
        self.assertEqual(delivery.poll(22.0), Delivered((), ("b",)))
        self.assertEqual(
            seen,
            [
                [FirstToken(12.0, "a"), FirstToken(12.0, "b")],
                [
                    FirstToken(22.0, "c"),
                    Completion(22.0, "b", 1),
                    Step(22.0, ("c", "a")),
                ],
            ],
        )

    def test_a_report_of_no_tokens_counts_for_nothing(self) -> None:
        delivery = Delivery(PROFILE, "eager")
        arrive(delivery, 0.0, "a")
        delivery.tokens(10.0, "a", 0)
        delivery.tokens(10.0, "a", -1)
        self.assertIsNone(delivery.boundary)
        self.assertNotIn("a", delivery.relayed)
        self.assertEqual(delivery.next_wake_ms(), CUTOFF_MS)

    def test_a_released_requests_tokens_still_go_with_the_boundary(self) -> None:
        """A client that leaves mid-window: its tokens reach the Router with the
        boundary, which skips the request it no longer holds."""
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        arrive(delivery, 0.0, "a")
        delivery.tokens(10.0, "a", 2)
        delivery.apply(delivery.router.handle(Cancel(11.0, "a")))
        delivery.release("a")
        seen = batches(delivery)
        self.assertEqual(delivery.poll(12.0), Delivered((), ()))
        self.assertEqual(seen, [[FirstToken(12.0, "a"), Step(12.0, ("a",))]])
        self.assertNotIn("a", delivery.router.requests)


class Scripted(Policy):
    """Commits and keeps local every arrival, and sends a waiting request remote
    at the timer of the given kind."""

    def __init__(self, profile, kind: str = "cutoff") -> None:
        super().__init__(profile)
        self.kind = kind

    def on_event(self, event, snapshot) -> list:
        if isinstance(event, Arrival) and event.request_id.startswith("keep"):
            return [Mark(event.request_id), Dispatch((event.request_id,), "local")]
        if isinstance(event, Timer) and event.kind == self.kind:
            return [Dispatch((event.request_id,), "remote")]
        return []


class Requests(unittest.TestCase):
    def test_each_decision_label(self) -> None:
        """Why each request took its route, as its record says."""
        # A provider that streams slower than the TPOT is no remote route, so its
        # requests have no cutoff.
        slow = replace(
            PROFILE, provider=replace(PROFILE.provider, stream_ms_per_token=60.0)
        )
        labels = {}
        for policy, profile, request_id, prompt, at_ms in (
            ("eager", PROFILE, "huge", 9_000, 0.0),
            ("eager", SMALL_KV, "arrival", 100, 0.0),
            ("eager", PROFILE, "admitted", 100, 0.0),
            (Scripted(PROFILE), PROFILE, "keep", 100, 0.0),
            (Scripted(PROFILE), PROFILE, "cutoff", 100, CUTOFF_MS),
            (Scripted(slow, "latest_local"), slow, "latest", 100, LATEST_LOCAL_MS),
        ):
            delivery = Delivery(profile, policy)
            delivery.arrive(0.0, request_id, prompt)
            delivery.poll(at_ms)
            labels[request_id] = delivery.decision(request_id)
        self.assertEqual(
            labels,
            {
                "huge": "remote_over_context",
                "arrival": "remote_at_arrival",
                "admitted": "admitted",
                "keep": "committed",
                "cutoff": "remote_at_cutoff",
                "latest": "remote_at_latest_start",
            },
        )

    def test_a_host_may_give_its_remote_latency(self) -> None:
        delivery = Delivery(PROFILE, Heard(PROFILE))
        delivery.arrive(0.0, "a", 100, remote_ttft_ms=100.0)
        self.assertEqual(delivery.next_wake_ms(), 500.0 - 100.0 - 30.0)

    def test_cancelling_delivers_only_that_streams_buffered_tokens(self) -> None:
        delivery = Delivery(PROFILE, "eager", step_window_ms=10.0)
        for request in ("a", "b"):
            delivery.arrive(0.0, request, 100)
            delivery.tokens(100.0, request, 2)
        delivery.cancel(101.0, "a")
        summary = delivery.settle("a", ended="cancelled")
        self.assertEqual((summary.first_token_ms, summary.output_tokens), (100.0, 2))
        self.assertEqual(summary.completion_ms, 101.0)
        self.assertFalse(summary.ttft_miss or summary.tpot_miss)
        self.assertEqual(delivery.requests["b"].generated, 0)
        self.assertEqual(delivery.next_wake_ms(), 110.0)
        self.assertEqual(delivery.poll(110.0), Delivered((), ()))
        self.assertEqual(delivery.requests["b"].generated, 2)
        self.assertEqual(delivery.snapshot().decodes, 1)

    def test_an_observation_does_not_move_the_boundary_clock_back(self) -> None:
        delivery = Delivery(PROFILE, "eager", step_window_ms=10.0)
        delivery.arrive(0.0, "a", 100)
        delivery.arrive(550.0, "b", 100)
        delivery.tokens(560.0, "a", 1, observed_ms=490.0)
        delivery.flush(562.0)
        self.assertEqual(delivery.requests["a"].first_token_ms, 490.0)
        self.assertEqual(delivery.snapshot().now_ms, 562.0)
        self.assertEqual(delivery.router.boundary_ms, 562.0)
        delivery.tokens(600.0, "a", 2, observed_ms=530.0, last_ms=595.0)
        delivery.complete(603.0, "a", 3, observed_ms=596.0)
        delivery.poll(610.0)
        summary = delivery.settle("a")
        self.assertEqual(
            (summary.first_token_ms, summary.completion_ms), (490.0, 596.0)
        )
        self.assertFalse(summary.ttft_miss)
        self.assertTrue(summary.tpot_miss)
        self.assertEqual(summary.tpot_overrun_ms, 5.0)

    def test_an_id_still_held_is_refused(self) -> None:
        """Until it is settled, and until its tokens are delivered."""
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        delivery.arrive(0.0, "a", 100)
        with self.assertRaises(ValueError):
            delivery.arrive(1.0, "a", 100)
        delivery.tokens(10.0, "a", 2)
        delivery.cancel(11.0, "a")
        delivery.settle("a", [10.0, 10.0], ended="cancelled")
        with self.assertRaises(ValueError):
            delivery.arrive(11.0, "a", 100)
        delivery.poll(12.0)
        self.assertEqual(delivery.arrive(13.0, "a", 100), [Dispatch(("a",), "local")])

    def test_a_request_settles_once_it_has_ended(self) -> None:
        """A local request ends with the boundary its completion goes with; its
        summary scores it, and settling releases it."""
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        delivery.arrive(0.0, "a", 100, session_id="s")
        with self.assertRaises(ValueError):
            delivery.settle("a", [])
        delivery.tokens(100.0, "a", 1)
        self.assertEqual(delivery.poll(102.0), Delivered((), ()))
        delivery.tokens(150.0, "a", 1)
        delivery.complete(150.0, "a", 2)
        with self.assertRaises(ValueError):
            delivery.settle("a", [100.0, 150.0])
        self.assertEqual(delivery.poll(152.0), Delivered((), ("a",)))
        summary = delivery.settle("a", [100.0, 150.0])
        self.assertEqual(
            (
                summary.session_id,
                summary.route,
                summary.decision,
                summary.output_tokens,
            ),
            ("s", "local", "admitted", 2),
        )
        self.assertEqual(
            (summary.ttft_miss, summary.tpot_miss, summary.tpot_overrun_ms),
            (False, False, 0.0),
        )
        self.assertNotIn("a", delivery.requests)
        with self.assertRaises(TypeError):
            delivery.requests["a"] = None

    def test_a_remote_request_settles_once_its_stream_ends(self) -> None:
        delivery = Delivery(SMALL_KV, "eager")
        self.assertEqual(delivery.arrive(0.0, "a", 100), [Dispatch(("a",), "remote")])
        delivery.remote_first_token(320.0, "a")
        delivery.remote_complete(400.0, "a", 9)
        summary = delivery.settle("a", [320.0, 400.0])
        self.assertEqual(
            (
                summary.route,
                summary.decision,
                summary.first_token_ms,
                summary.ttft_miss,
            ),
            ("remote", "remote_at_arrival", 320.0, False),
        )
        self.assertEqual(delivery.completed, 1)

    def test_settle_distinguishes_an_explicit_empty_token_list_from_none(self) -> None:
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        delivery.arrive(0.0, "a", 100)
        delivery.tokens(100.0, "a", 1)
        delivery.complete(120.0, "a", 1)
        delivery.poll(122.0)
        summary = delivery.settle("a", [])
        self.assertTrue(summary.ttft_miss)

    def test_timed_router_guards_released_or_completed_requests(self) -> None:
        delivery = Delivery(PROFILE, "eager", step_window_ms=2.0)
        delivery.arrive(0.0, "a", 100)
        delivery.tokens(100.0, "a", 1)
        delivery.complete(120.0, "a", 3)
        delivery.poll(122.0)
        delivery.router.handle(Cancel(125.0, "a"))
        self.assertEqual(delivery.requests["a"].output_tokens, 3)
        delivery.router.release("a")
        self.assertIn("a", delivery.router.token_ms)
        delivery.router.handle(FirstToken(130.0, "a"))
        delivery.router.handle(Cancel(131.0, "a"))
        delivery.release("a")
        self.assertNotIn("a", delivery.router.token_ms)


class Shell(unittest.TestCase):
    """Nimbus on a real event loop: a cutoff 10 ms after arrival, past a provider
    line of 460 ms."""

    PROFILE = replace(PROFILE, provider=replace(PROFILE.provider, ttft_fixed_ms=460.0))

    def dispatches(self, close: bool = False) -> list[tuple[str, str]]:
        sent: list[tuple[str, str]] = []

        async def serve() -> None:
            nimbus = Nimbus(
                self.PROFILE,
                "lazy",
                on_dispatch=lambda request_id, route: sent.append((request_id, route)),
                on_applied=lambda: None,
                on_settled=lambda request_ids: None,
                loop=asyncio.get_running_loop(),
            )
            for request_id in "ab":
                arrival = Arrival(nimbus.now_ms(), request_id, 100)
                nimbus.apply(nimbus.router.handle(arrival))
            if close:
                nimbus.close()
            await asyncio.sleep(0.05)

        asyncio.run(serve())
        return sent

    def test_a_timer_fires_through_the_event_loop(self) -> None:
        self.assertEqual(self.dispatches(), [("a", "local"), ("b", "remote")])

    def test_nothing_fires_once_the_driver_is_closed(self) -> None:
        self.assertEqual(self.dispatches(close=True), [("a", "local")])

    def test_a_dispatch_written_at_arrival_has_its_label_already(self) -> None:
        """The host may log why a request went where it did as it writes it."""
        labels: list[str] = []

        async def serve() -> None:
            nimbus = Nimbus(
                SMALL_KV,
                "eager",
                on_dispatch=lambda request_id, route: labels.append(
                    nimbus.decision(request_id)
                ),
                on_applied=lambda: None,
                on_settled=lambda request_ids: None,
                loop=asyncio.get_running_loop(),
            )
            nimbus.arrive("a", 100)
            nimbus.close()

        asyncio.run(serve())
        self.assertEqual(labels, ["remote_at_arrival"])


class Leases(unittest.TestCase):
    """A request through Nimbus as an async context, on a real event loop."""

    # A cutoff 10 ms after arrival, past a provider line of 460 ms.
    SOON = replace(PROFILE, provider=replace(PROFILE.provider, ttft_fixed_ms=460.0))

    def test_a_request_routed_as_it_arrives_enters_at_once(self) -> None:
        """No turn of the event loop passes between entering and the route; the
        remote request settles as the block ends."""

        async def serve():
            nimbus = Nimbus(SMALL_KV, "eager", loop=asyncio.get_running_loop())
            turned: list[bool] = []
            asyncio.get_running_loop().call_soon(turned.append, True)
            async with nimbus.lease("a", 100) as lease:
                at_once = not turned
                lease.tokens(3)
            nimbus.close()
            return nimbus, lease, at_once

        nimbus, lease, at_once = asyncio.run(serve())
        self.assertTrue(at_once)
        self.assertEqual((lease.route, lease.decision), ("remote", "remote_at_arrival"))
        self.assertEqual(
            (lease.summary.route, lease.summary.output_tokens), ("remote", 3)
        )
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))

    def test_a_local_request_settles_with_its_completions_boundary(self) -> None:
        """The route's own count of the output wins over the tokens reported."""

        async def serve():
            loop = asyncio.get_running_loop()
            nimbus = Nimbus(PROFILE, "eager", loop=loop, step_window_ms=5.0)
            async with nimbus.lease("a", 100, session_id="s") as lease:
                route = lease.route
                lease.tokens(1)
                await asyncio.sleep(0.01)
                lease.tokens(2)
                lease.done(4)
            nimbus.close()
            return nimbus, lease, route

        nimbus, lease, route = asyncio.run(serve())
        summary = lease.summary
        self.assertEqual(route, "local")
        self.assertEqual(
            (
                summary.route,
                summary.decision,
                summary.output_tokens,
                summary.session_id,
            ),
            ("local", "admitted", 4, "s"),
        )
        self.assertEqual(len(lease.token_ms), 3)
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))

    def test_a_held_request_enters_once_the_router_routes_it(self) -> None:
        """Lazy releases "a" to the idle engine and holds "b" behind
        it, which enters at its cutoff, 10 ms in, routed remote."""

        async def serve():
            nimbus = Nimbus(self.SOON, "lazy", loop=asyncio.get_running_loop())
            # "b" enters while "a" holds the engine, and leaves first.
            async with (
                nimbus.lease("a", 100) as first,
                nimbus.lease("b", 100) as second,
            ):
                pass
            nimbus.close()
            return nimbus, first, second

        nimbus, first, second = asyncio.run(serve())
        self.assertEqual(first.route, "local")
        self.assertEqual(
            (second.route, second.decision), ("remote", "remote_at_cutoff")
        )
        self.assertEqual(
            [first.summary.decision, second.summary.decision],
            ["admitted", "remote_at_cutoff"],
        )
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))

    def test_an_exception_in_the_block_settles_the_request_as_failed(self) -> None:
        async def serve():
            nimbus = Nimbus(PROFILE, "eager", loop=asyncio.get_running_loop())
            lease = nimbus.lease("a", 100)
            with self.assertRaises(RuntimeError):
                async with lease:
                    lease.tokens(1)
                    raise RuntimeError("the stream broke")
            nimbus.close()
            return nimbus, lease

        nimbus, lease = asyncio.run(serve())
        self.assertEqual(lease.summary.decision, "failed")
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))

    def test_a_request_cancelled_while_it_waits_is_cancelled(self) -> None:
        """ "b" waits behind "a" for its 170 ms cutoff; its task is cancelled 20 ms
        in, and the request leaves the queue then."""

        async def serve():
            nimbus = Nimbus(PROFILE, "lazy", loop=asyncio.get_running_loop())
            waiting = nimbus.lease("b", 100)

            async def hold() -> None:
                async with waiting:
                    pass

            async with nimbus.lease("a", 100):
                task = asyncio.ensure_future(hold())
                await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                gone = "b" not in nimbus.requests
            nimbus.close()
            return nimbus, waiting, gone

        nimbus, waiting, gone = asyncio.run(serve())
        self.assertTrue(gone)
        self.assertEqual((waiting.route, waiting.summary.decision), (None, "cancelled"))
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))

    def test_an_id_held_by_a_lease_is_refused(self) -> None:
        async def serve():
            nimbus = Nimbus(PROFILE, "eager", loop=asyncio.get_running_loop())
            async with nimbus.lease("a", 100):
                with self.assertRaises(ValueError):
                    async with nimbus.lease("a", 100):
                        pass
            nimbus.close()
            return nimbus

        nimbus = asyncio.run(serve())
        self.assertEqual((nimbus.requests, nimbus.leases), ({}, {}))


if __name__ == "__main__":
    unittest.main()
