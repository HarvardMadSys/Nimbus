"""The sans-I/O Router on scripted events, with scripted arrivals: deadlines,
cutoffs, timers, dispatch, state, the cached prefix, including one a waiting
request loses, and requests past an engine's context shorter than the model's,
which go to the provider before the policy sees them."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

from llm_nimbus.policies import Policy, make_policy
from llm_nimbus.profile import Profile
from llm_nimbus.router import (
    Arrival,
    CacheLost,
    Completion,
    Dispatch,
    FirstToken,
    Router,
    SetTimer,
    Step,
    Timer,
)
from tests.fixtures import PROFILE


def router(policy_name: str, profile: Profile = PROFILE) -> Router:
    return Router(profile, make_policy(policy_name, profile))


class Hold(Policy):
    """Leaves every request waiting."""

    def on_event(self, event, snapshot) -> list:
        return []


class Admission(unittest.TestCase):
    def test_arrival_sets_deadline_cutoff_and_timers(self) -> None:
        r = router("eager", replace(PROFILE, kv_capacity_tokens=4_096))
        intents = r.handle(Arrival(1_000.0, "a", 1_000))
        state = r.requests["a"]
        self.assertEqual(state.ttft_deadline_ms, 1_500.0)
        # The deadline less the provider's 300 ms line and its 30 ms margin.
        self.assertEqual(state.cutoff_ms, 1_500.0 - 300.0 - 30.0)
        self.assertEqual(state.latest_local_ms, 1_500.0 - 20.0)
        self.assertEqual(state.allowance, 4_096)
        self.assertIn(SetTimer(1_170.0, "a", "cutoff"), intents)
        self.assertIn(SetTimer(1_480.0, "a", "latest_local"), intents)
        self.assertIn(Dispatch(("a",), "remote"), intents)
        self.assertEqual(state.status, "remote")

    def test_a_cached_prefix_shortens_the_planned_prefill(self) -> None:
        r = router("eager")
        r.handle(Arrival(0.0, "a", 1_000, cached_tokens=900))
        # 100 computed tokens: 10 ms of batch overhead and 1 ms of work.
        self.assertEqual(r.requests["a"].latest_local_ms, 500.0 - 11.0)

    def test_a_lost_cached_prefix_moves_the_latest_local_start_earlier(self) -> None:
        """The engine gave the place holding a waiting request's prefix to another
        request: its prefill computes the whole prompt, so its latest local start
        comes earlier, and its timer with it."""
        r = Router(PROFILE, Hold(PROFILE))
        r.handle(Arrival(0.0, "a", 1_000, cached_tokens=900))
        intents = r.handle(CacheLost(5.0, "a"))
        self.assertEqual(r.requests["a"].cached_tokens, 0)
        # 1,000 computed tokens: 10 ms of batch overhead and 10 ms of work.
        self.assertEqual(r.requests["a"].latest_local_ms, 500.0 - 20.0)
        self.assertEqual(intents, [SetTimer(480.0, "a", "latest_local")])

    def test_a_cached_prefix_shrinks_only_to_what_the_engine_still_holds(
        self,
    ) -> None:
        """The engine evicted the state a waiting request's prefix ended at, but
        holds a shallower one: its prefill computes the rest. An estimate never
        rises while the request waits."""
        r = Router(PROFILE, Hold(PROFILE))
        r.handle(Arrival(0.0, "a", 1_000, cached_tokens=900))
        intents = r.handle(CacheLost(5.0, "a", 400))
        self.assertEqual(r.requests["a"].cached_tokens, 400)
        # 600 computed tokens: 10 ms of batch overhead and 6 ms of work.
        self.assertEqual(intents, [SetTimer(484.0, "a", "latest_local")])
        self.assertEqual(r.handle(CacheLost(6.0, "a", 700)), [])
        self.assertEqual(r.requests["a"].cached_tokens, 400)

    def test_the_hosts_remote_latency_places_the_cutoff(self) -> None:
        """The host's remote route answers in 100 ms, not the profile's 300. One
        too slow for the 500 ms budget puts the cutoff before the arrival, as the
        provider's line would. A host with no remote route gives inf, and the
        request has no cutoff, as one the provider cannot stream on pace."""
        r = Router(PROFILE, Hold(PROFILE))
        r.handle(Arrival(1_000.0, "a", 1_000, remote_ttft_ms=100.0))
        self.assertEqual(r.requests["a"].cutoff_ms, 1_500.0 - 100.0 - 30.0)
        intents = r.handle(Arrival(1_000.0, "late", 1_000, remote_ttft_ms=600.0))
        self.assertEqual(r.requests["late"].cutoff_ms, 870.0)
        self.assertIn(SetTimer(870.0, "late", "cutoff"), intents)
        intents = r.handle(Arrival(1_000.0, "b", 1_000, remote_ttft_ms=math.inf))
        # Plus infinity, the same as with no remote route of the profile's.
        self.assertEqual(r.requests["b"].cutoff_ms, math.inf)
        self.assertFalse(
            any(isinstance(i, SetTimer) and i.kind == "cutoff" for i in intents)
        )

    def test_a_provider_that_cannot_meet_the_budget_puts_the_cutoff_before_arrival(
        self,
    ) -> None:
        # The 500 ms budget less the provider's 600 ms line and 30 ms margin: the
        # cutoff falls 130 ms before the arrival, so its timer fires at once.
        slow = replace(PROFILE, provider=replace(PROFILE.provider, ttft_fixed_ms=600.0))
        r = router("eager", slow)
        intents = r.handle(Arrival(0.0, "a", 100))
        self.assertEqual(r.requests["a"].cutoff_ms, -130.0)
        self.assertIn(SetTimer(-130.0, "a", "cutoff"), intents)

    def test_no_cutoff_when_the_provider_streams_slower_than_the_tpot(self) -> None:
        slow = replace(
            PROFILE, provider=replace(PROFILE.provider, stream_ms_per_token=60.0)
        )
        r = router("eager", slow)
        intents = r.handle(Arrival(0.0, "a", 100))
        self.assertTrue(math.isinf(r.requests["a"].cutoff_ms))
        self.assertFalse(
            any(isinstance(i, SetTimer) and i.kind == "cutoff" for i in intents)
        )


class Heard(Hold):
    """Leaves every request waiting, and keeps the events it is asked about."""

    def __init__(self, profile: Profile) -> None:
        super().__init__(profile)
        self.events: list = []

    def on_event(self, event, snapshot) -> list:
        self.events.append(event)
        return []


class EngineContext(unittest.TestCase):
    """An engine whose context is shorter than the model's, as llama.cpp's slots are:
    8,192 tokens beside 16,384."""

    SLOTS = replace(PROFILE, model_context_tokens=16_384)

    def test_a_request_past_the_engine_goes_remote_before_the_policy(self) -> None:
        policy = Heard(self.SLOTS)
        r = Router(self.SLOTS, policy)
        # Without a limit, a prompt must leave the 4,096-token output allowance.
        r.handle(Arrival(0.0, "fits", 4_096))
        intents = r.handle(Arrival(0.0, "long", 4_097))
        self.assertEqual(intents, [Dispatch(("long",), "remote")])
        self.assertEqual(
            (r.requests["long"].status, r.requests["long"].over_context),
            ("remote", True),
        )
        self.assertEqual(
            (r.requests["fits"].status, r.requests["fits"].over_context),
            ("waiting", False),
        )
        self.assertEqual([e.request_id for e in policy.events], ["fits"])

    def test_a_sim_request_s_own_length_decides_though_it_is_not_planned(
        self,
    ) -> None:
        # A sim request runs exactly its limit, so the engine must hold it, while
        # the router plans it as a request without one.
        r = Router(self.SLOTS, Hold(self.SLOTS))
        r.handle(Arrival(0.0, "short", 8_000, output_limit=192))
        r.handle(Arrival(0.0, "long", 8_000, output_limit=193))
        self.assertEqual(r.requests["short"].status, "waiting")
        self.assertEqual(r.requests["short"].allowance, 192)
        self.assertEqual(r.requests["long"].status, "remote")


class DispatchAtArrival(unittest.TestCase):
    def test_dispatches_local_at_arrival_and_books_the_prefill(self) -> None:
        r = router("eager")
        intents = r.handle(Arrival(0.0, "a", 1_000))
        self.assertIn(Dispatch(("a",), "local"), intents)
        self.assertEqual(r.requests["a"].status, "dispatched")
        self.assertEqual(r.gpu_free_ms, 10.0 + 0.01 * 1_000)
        snapshot = r.snapshot()
        self.assertEqual(snapshot.in_flight_ids, ("a",))
        self.assertEqual(snapshot.kv_reserved, 1_000 + 4_096)

    def test_the_gpu_is_free_from_a_batchs_last_first_token(self) -> None:
        # Two prefills booked back to back, to 20 and 40 ms. While the second still
        # prefills, its booking stands. Once its first token has come, sooner than
        # booked, the GPU is free from then: the next batch is booked from the
        # clock, so a run of batches that end early cannot push the booked
        # timeline ever further past it.
        r = router("eager", replace(PROFILE, kv_capacity_tokens=12_000))
        r.handle(Arrival(0.0, "a", 1_000))
        r.handle(Arrival(0.0, "b", 1_000))
        self.assertEqual(r.gpu_free_ms, 40.0)
        r.handle(FirstToken(12.0, "a"))
        self.assertEqual(r.snapshot().gpu_free_ms, 40.0)
        r.handle(FirstToken(25.0, "b"))
        self.assertEqual(r.snapshot().gpu_free_ms, 25.0)

    def test_a_request_that_cannot_fit_goes_remote(self) -> None:
        r = router("eager")
        intents = r.handle(Arrival(0.0, "big", 7_000))
        # 7,000 prompt tokens plus the 1,192 output tokens the context leaves fit the
        # context and the pool, so this one goes local; a prompt that fills the context
        # leaves no room for output and goes remote.
        self.assertIn(Dispatch(("big",), "local"), intents)
        intents = router("eager").handle(Arrival(0.0, "huge", 8_192))
        self.assertIn(Dispatch(("huge",), "remote"), intents)

    def test_a_request_too_large_for_the_entire_kv_pool_never_queues(self) -> None:
        profile = replace(PROFILE, kv_capacity_tokens=4_096)
        for policy in ("eager", "lazy"):
            with self.subTest(policy=policy):
                intents = router(policy, profile).handle(Arrival(0.0, "a", 1_000))
                self.assertIn(Dispatch(("a",), "remote"), intents)

    def test_cutoff_after_the_first_token_is_ignored(self) -> None:
        r = router("lazy")
        r.handle(Arrival(0.0, "a", 1_000))
        r.handle(FirstToken(50.0, "a"))
        self.assertEqual(r.handle(Timer(200.0, "a", "cutoff")), [])
        self.assertEqual(r.requests["a"].status, "resident")


class Lazy(unittest.TestCase):
    """Lazy releases batches in arrival order. Only requests still waiting
    in the router can go remote at their cutoff."""

    # Whether the engine mixes, in each run of a test.
    ENGINES = (False, True)

    def test_an_idle_engine_gets_an_arrival_at_once(self) -> None:
        for mixed in self.ENGINES:
            with self.subTest(mixed=mixed):
                r = router("lazy", replace(PROFILE, mixed_batches=mixed))
                intents = r.handle(Arrival(0.0, "a", 1_000))
                self.assertIn(Dispatch(("a",), "local"), intents)

    def test_arrivals_wait_for_every_released_requests_first_token(self) -> None:
        for mixed in self.ENGINES:
            with self.subTest(mixed=mixed):
                r = router("lazy", replace(PROFILE, mixed_batches=mixed))
                r.handle(Arrival(0.0, "a", 100, max_new_tokens=100))
                r.handle(Arrival(5.0, "b", 100, max_new_tokens=100))
                r.handle(Arrival(6.0, "c", 100, max_new_tokens=100))
                self.assertEqual([r.requests[i].status for i in "bc"], ["waiting"] * 2)
                intents = r.handle(FirstToken(20.0, "a"))
                self.assertIn(Dispatch(("b", "c"), "local"), intents)

    def test_a_held_request_goes_remote_at_its_cutoff_and_a_released_one_stays(
        self,
    ) -> None:
        for mixed in self.ENGINES:
            with self.subTest(mixed=mixed):
                r = router("lazy", replace(PROFILE, mixed_batches=mixed))
                r.handle(Arrival(0.0, "a", 100, max_new_tokens=100))
                r.handle(Arrival(5.0, "b", 100, max_new_tokens=100))
                a_cutoff = Timer(r.requests["a"].cutoff_ms, "a", "cutoff")
                self.assertEqual(r.handle(a_cutoff), [])
                self.assertEqual(r.requests["a"].status, "dispatched")
                intents = r.handle(Timer(r.requests["b"].cutoff_ms, "b", "cutoff"))
                self.assertEqual(intents, [Dispatch(("b",), "remote")])

    def test_a_request_the_provider_cannot_serve_on_time_goes_remote_at_once(
        self,
    ) -> None:
        # The provider's 600 ms line misses the 500 ms budget, so each cutoff falls
        # before its arrival. "a" finds the engine idle and starts there; "b",
        # held behind it, goes remote when its cutoff timer fires, at once.
        slow = replace(PROFILE, provider=replace(PROFILE.provider, ttft_fixed_ms=600.0))
        for mixed in self.ENGINES:
            with self.subTest(mixed=mixed):
                r = router("lazy", replace(slow, mixed_batches=mixed))
                intents = r.handle(Arrival(0.0, "a", 100, max_new_tokens=100))
                self.assertIn(Dispatch(("a",), "local"), intents)
                self.assertEqual(r.handle(Timer(0.0, "a", "cutoff")), [])
                r.handle(Arrival(5.0, "b", 100, max_new_tokens=100))
                self.assertEqual(r.requests["b"].status, "waiting")
                intents = r.handle(Timer(5.0, "b", "cutoff"))
                self.assertEqual(intents, [Dispatch(("b",), "remote")])

    def test_a_batch_is_what_the_engines_next_pass_takes(self) -> None:
        # Behind "a", three 100-token prompts wait. A 200-token pass takes two of
        # them; on an engine that mixes, the resident's decode takes a token of it,
        # and the second's 99 tokens left fall short of the 100-token minimum chunk.
        for mixed, taken in zip(self.ENGINES, (("b", "c"), ("b",)), strict=True):
            with self.subTest(mixed=mixed):
                profile = replace(
                    PROFILE,
                    chunk_size_tokens=200,
                    min_chunk_tokens=100,
                    mixed_batches=mixed,
                )
                r = router("lazy", profile)
                r.handle(Arrival(0.0, "a", 100, max_new_tokens=100))
                for at, request_id in ((5.0, "b"), (6.0, "c"), (7.0, "d")):
                    r.handle(Arrival(at, request_id, 100, max_new_tokens=100))
                intents = r.handle(FirstToken(20.0, "a"))
                self.assertIn(Dispatch(taken, "local"), intents)
                self.assertEqual(r.requests["d"].status, "waiting")

    def test_a_request_that_does_not_fit_holds_back_those_behind_it(self) -> None:
        # Beside the resident's 8,096 reserved tokens, "b" needs 5,096 more of the
        # 10,000, while "c" would fit. It waits behind "b" until "a" ends.
        for mixed in self.ENGINES:
            with self.subTest(mixed=mixed):
                r = router("lazy", replace(PROFILE, mixed_batches=mixed))
                r.handle(Arrival(0.0, "a", 4_000))
                r.handle(FirstToken(50.0, "a"))
                r.handle(Arrival(60.0, "b", 1_000))
                r.handle(Arrival(61.0, "c", 100, max_new_tokens=100))
                self.assertEqual([r.requests[i].status for i in "bc"], ["waiting"] * 2)
                intents = r.handle(Completion(100.0, "a", 2))
                self.assertIn(Dispatch(("b", "c"), "local"), intents)


class Eager(unittest.TestCase):
    """An arrival goes local only if the engine could start it at its next
    boundary, and remote at once otherwise; neither route is revisited."""

    # One chunk holds 1,500 prompt tokens, and the pool holds every reservation.
    CHUNKED = replace(PROFILE, chunk_size_tokens=1_500, kv_capacity_tokens=100_000)

    def test_an_arrival_the_next_pass_cannot_also_take_goes_remote_at_once(
        self,
    ) -> None:
        # Nothing lacks a first token, so "a" starts whatever its length. "b" and
        # "a" together hold more prompt work than one 1,500-token chunk; "c", whose
        # 900 cached tokens leave 100 to prefill, and "a" fit, with "b" gone.
        r = router("eager", self.CHUNKED)
        self.assertIn(Dispatch(("a",), "local"), r.handle(Arrival(0.0, "a", 1_400)))
        intents = r.handle(Arrival(1.0, "b", 600))
        self.assertIn(Dispatch(("b",), "remote"), intents)
        intents = r.handle(Arrival(2.0, "c", 1_000, cached_tokens=900))
        self.assertIn(Dispatch(("c",), "local"), intents)
        # Once "a" and "c" have their first tokens, the prefill path is free again.
        r.handle(FirstToken(30.0, "a"))
        r.handle(FirstToken(31.0, "c"))
        self.assertIn(Dispatch(("d",), "local"), r.handle(Arrival(40.0, "d", 600)))

    def test_a_full_pool_or_running_cap_sends_an_arrival_remote(self) -> None:
        # Two 1,000-token prompts each reserve 5,096 tokens of the 10,000-token
        # pool, so the second goes remote though the first decodes.
        r = router("eager")
        r.handle(Arrival(0.0, "a", 1_000))
        r.handle(FirstToken(20.0, "a"))
        self.assertIn(Dispatch(("b",), "remote"), r.handle(Arrival(30.0, "b", 1_000)))
        capped = router("eager", replace(PROFILE, max_running_requests=1))
        capped.handle(Arrival(0.0, "a", 100))
        capped.handle(FirstToken(20.0, "a"))
        intents = capped.handle(Arrival(30.0, "b", 100))
        self.assertIn(Dispatch(("b",), "remote"), intents)

    def test_a_local_request_stays_local_past_its_cutoff(self) -> None:
        r = router("eager", replace(self.CHUNKED, mixed_batches=True))
        r.handle(Arrival(0.0, "a", 1_000))
        self.assertEqual(r.handle(Timer(170.0, "a", "cutoff")), [])
        self.assertEqual(r.requests["a"].status, "dispatched")


class State(unittest.TestCase):
    def test_tokens_and_completion_update_the_state(self) -> None:
        r = router("eager")
        r.handle(Arrival(0.0, "t1", 100, session_id="s"))
        r.handle(FirstToken(50.0, "t1"))
        r.handle(Step(70.0, ("t1",)))
        r.handle(Step(90.0, ("t1",)))
        snapshot = r.snapshot()
        self.assertEqual(snapshot.residents[0].generated, 3)
        self.assertEqual(snapshot.decodes, 2)
        self.assertEqual(snapshot.kv_in_use, 100 - 1 + 3)
        r.handle(Completion(110.0, "t1", output_tokens=3))
        self.assertEqual(r.requests["t1"].status, "done")
        self.assertEqual(r.requests["t1"].session_id, "s")
        self.assertEqual(r.completed, 1)
        r.release("t1")
        self.assertEqual(r.requests, {})

    def test_a_timer_for_a_finished_request_does_nothing(self) -> None:
        r = router("lazy")
        r.handle(Arrival(0.0, "a", 10))
        r.handle(FirstToken(20.0, "a"))
        r.handle(Completion(40.0, "a", 1))
        self.assertEqual(r.handle(Timer(200.0, "a", "cutoff")), [])


class MixedEngine(unittest.TestCase):
    MIXED = replace(PROFILE, chunk_size_tokens=100, mixed_batches=True)

    def test_a_dispatch_books_the_passes_and_the_tokens_they_give_residents(
        self,
    ) -> None:
        # The engine decodes the resident once more first, the step it runs ahead
        # of the router. The resident leaves 99 tokens a pass, so the 250-token
        # prompt then takes three passes, each also decoding the resident, which
        # then has five tokens.
        r = router("eager", self.MIXED)
        r.handle(Arrival(0.0, "res", 100))
        r.handle(FirstToken(20.0, "res"))
        r.handle(Arrival(20.0, "long", 250))
        snapshot = r.snapshot()
        self.assertEqual(snapshot.block_end_counts, {"res": 5})
        passes = self.MIXED.block([(100, 2)], [(250, 0)], planned=True)
        self.assertEqual(len(passes), 3)
        ahead_ms = self.MIXED.decode_ms(1, 100)
        self.assertAlmostEqual(
            snapshot.gpu_free_ms, 20.0 + ahead_ms + passes[-1].end_ms
        )


class DecodeCount(unittest.TestCase):
    """The decode steps the engine has run, as tokens show them, and where each
    first token falls among them."""

    MIXED = replace(PROFILE, chunk_size_tokens=100, mixed_batches=True)

    def test_a_resident_that_ends_with_a_step_still_counts_it(self) -> None:
        """A boundary's completions come before its step's tokens: "r" ends with
        the pass that finishes "n"'s prompt, and that pass still counts as a
        decode step."""
        r = router("eager", self.MIXED)
        r.handle(Arrival(0.0, "r", 100))
        r.handle(FirstToken(10.0, "r"))
        r.handle(Step(20.0, ("r",)))
        r.handle(Arrival(20.0, "n", 50))
        r.handle_batch(
            [FirstToken(40.0, "n"), Completion(40.0, "r", 3), Step(40.0, ("r",))]
        )
        self.assertEqual(r.snapshot().decodes, 2)
        self.assertEqual(r.requests["n"].decodes_at_first, 2)

    def test_a_first_token_keeps_its_anchor_when_its_decodes_come_later(
        self,
    ) -> None:
        # Prefilling first, "n" gets its first token, then two decode steps run.
        # "r"'s tokens from them come with "n"'s first token, and "n"'s own a window
        # later: the engine ran two decode steps, not four.
        r = router("eager")
        r.handle(Arrival(0.0, "r", 100))
        r.handle(FirstToken(10.0, "r"))
        r.handle(Arrival(20.0, "n", 100))
        r.handle_batch([FirstToken(40.0, "n"), Step(40.0, ("r", "r"))])
        self.assertEqual(r.requests["n"].decodes_at_first, 0)
        r.handle_batch([Step(45.0, ("n", "n"))])
        self.assertEqual(r.decodes, 2)

    def two_passes_into_a_long_prompt(self) -> Router:
        """A resident, and a 250-token prompt two of its three mixed passes in."""
        r = router("eager", self.MIXED)
        r.handle(Arrival(0.0, "res", 100))
        r.handle(FirstToken(20.0, "res"))
        r.handle(Arrival(20.0, "long", 250))
        r.handle(Step(40.0, ("res",)))
        r.handle(Step(60.0, ("res",)))
        return r

    def test_a_first_token_counts_the_decode_step_of_its_own_pass(self) -> None:
        # The third pass gives the resident its fourth token, its third decode,
        # and "long" its first token, which the server delivers first.
        r = self.two_passes_into_a_long_prompt()
        r.handle_batch([FirstToken(80.0, "long"), Step(80.0, ("res",))])
        self.assertEqual(r.decodes, 3)
        self.assertEqual(r.requests["long"].decodes_at_first, 3)

    def test_a_member_that_completes_with_its_first_token_still_ends_its_batch(
        self,
    ) -> None:
        # "long" completes with its first token, so the snapshot no longer holds
        # it, but its batch still ended at decode 3.
        r = self.two_passes_into_a_long_prompt()
        self.assertIsNone(r.snapshot().batch_end_decodes)
        r.handle_batch(
            [
                FirstToken(80.0, "long"),
                Completion(80.0, "long", 1),
                Step(80.0, ("res",)),
            ]
        )
        snapshot = r.snapshot()
        self.assertEqual([s.request_id for s in snapshot.residents], ["res"])
        self.assertEqual(snapshot.batch_end_decodes, 3)


if __name__ == "__main__":
    unittest.main()
