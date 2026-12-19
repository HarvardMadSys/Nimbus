"""The SLO-aware policies on scripted events: admission at boundaries, giving up or
committing at the cutoff, and plan execution; and on random workloads
served by engine_model.py, in slot order and with split prompts too, and one or two
steps ahead of the router, where every local token comes on time, as it would
not under plans that ignored the slots' order or the steps ahead."""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace

from llm_nimbus.engine_model import ModeledEngine
from llm_nimbus.planning import DECODE, Planner, Prefill
from llm_nimbus.policies import make_policy
from llm_nimbus.profile import SLO, Profile, Provider, StepModel
from llm_nimbus.router import (
    Arrival,
    Dispatch,
    FirstToken,
    RequestState,
    Router,
    Snapshot,
    Step,
    Timer,
)
from llm_nimbus.tests.fixtures import PROFILE

SLOW = replace(PROFILE, step=replace(PROFILE.step, prefill_token_work_ms=1.0))
# Prefill at 1 ms a token, 5 ms decode steps, a 100 ms TTFT and 20 ms TPOT, and a
# provider whose first token takes 90 ms: chunks of a few dozen tokens make most
# prompts span several passes.
MODELED = Profile(
    name="modeled",
    workload="chat",
    step=StepModel(
        prefill_batch_overhead_ms=10.0,
        prefill_token_work_ms=1.0,
        prefill_attention_work_ms=0.0,
        decode_step_overhead_ms=5.0,
        decode_token_work_ms=0.0,
        decode_kv_attention_work_ms=0.0,
    ),
    slo=SLO(
        ttft_fixed_ms=100.0,
        ttft_per_token_ms=0.0,
        ttft_threshold_tokens=0,
        tpot_ms=20.0,
    ),
    provider=Provider(
        ttft_fixed_ms=90.0,
        ttft_per_input_token_ms=0.0,
        stream_ms_per_token=10.0,
        input_usd_per_token=1e-6,
        output_usd_per_token=2e-6,
    ),
    kv_capacity_tokens=200_000,
    context_tokens=8_192,
)
SLO_AWARE = ("greedy", "certified_commit")
SLOWER = replace(PROFILE, step=replace(PROFILE.step, prefill_token_work_ms=0.1))


def dispatches(intents) -> list[Dispatch]:
    return [i for i in intents if isinstance(i, Dispatch)]


def run(policy_name: str, profile=PROFILE) -> Router:
    return Router(profile, make_policy(policy_name, profile))


class GreedyAndCertifiedCommit(unittest.TestCase):
    def test_an_admissible_arrival_is_served_locally_at_once(self) -> None:
        for name in (
            "greedy",
            "certified_commit",
        ):
            with self.subTest(policy=name):
                r = run(name)
                intents = r.handle(Arrival(0.0, "a", 1_000))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "local")])

    def test_a_prompt_no_dedicated_prefill_serves_on_time_goes_remote_at_arrival(
        self,
    ) -> None:
        for name in (
            "greedy",
            "certified_commit",
        ):
            with self.subTest(policy=name):
                r = run(name, SLOW)
                intents = r.handle(Arrival(0.0, "a", 2_000))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])

    def load_resident_with_no_slack(self, r: Router) -> None:
        """A resident at its first token, with no slack, so a prefill pause is
        unaffordable until it banks some by decoding faster than TPOT."""
        r.handle(Arrival(0.0, "r", 1_000))
        r.handle(FirstToken(500.0, "r"))

    def test_the_deadline_counts_from_receipt_and_decisions_from_now(self) -> None:
        """A prompt that took 300 ms to tokenize has 200 ms left of its 500 ms
        budget, so a 300 ms dedicated prefill can no longer meet it, while the
        100 ms provider can: it goes remote at arrival."""
        slow = replace(
            PROFILE,
            step=replace(PROFILE.step, prefill_token_work_ms=0.1),
            provider=replace(PROFILE.provider, ttft_fixed_ms=100.0),
        )
        for name in (
            "greedy",
            "certified_commit",
        ):
            with self.subTest(policy=name):
                r = run(name, slow)
                intents = r.handle(Arrival(300.0, "a", 2_900, received_ms=0.0))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])
                self.assertEqual(r.requests["a"].ttft_deadline_ms, 500.0)

    def test_greedy_waits_then_gives_up_at_the_cutoff(self) -> None:
        r = run("greedy", SLOWER)
        self.load_resident_with_no_slack(r)
        intents = r.handle(Arrival(500.0, "a", 800))
        self.assertEqual(dispatches(intents), [])
        intents = r.handle(Timer(500.5, "a", "cutoff"))
        self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])

    def test_a_request_the_provider_cannot_serve_on_time_is_decided_at_arrival(
        self,
    ) -> None:
        """With the provider's line past the budget, the cutoff falls before the
        arrival. Behind a resident with no slack, greedy cannot admit "a" and
        sends it remote as its cutoff timer fires, at once; certified commitment
        decides then whether a plan keeps it: the same 90 ms prefill as below
        commits."""
        slow = replace(SLOWER, provider=replace(SLOWER.provider, ttft_fixed_ms=600.0))
        for name, committed in (("greedy", False), ("certified_commit", True)):
            with self.subTest(policy=name):
                r = run(name, slow)
                self.load_resident_with_no_slack(r)
                self.assertEqual(dispatches(r.handle(Arrival(500.0, "a", 800))), [])
                self.assertLess(r.requests["a"].cutoff_ms, 500.0)
                intents = r.handle(Timer(500.0, "a", "cutoff"))
                if committed:
                    self.assertEqual(dispatches(intents), [])
                    self.assertTrue(r.requests["a"].committed)
                else:
                    self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])

    def test_certified_commit_commits_at_the_cutoff_and_dispatches_after_the_plan(
        self,
    ) -> None:
        """A 90 ms prefill needs that much slack. The cutoff falls inside the first
        decode step, so the plan starts from that step's end with the resident one
        token further; it banks about 40 ms per decode, so one more decode
        suffices before the prefill. The engine runs that decode ahead of the
        router, so the prefill goes out as the first step ends."""
        for name in ("certified_commit",):
            with self.subTest(policy=name):
                r = run(name, SLOWER)
                self.load_resident_with_no_slack(r)
                self.assertEqual(dispatches(r.handle(Arrival(500.0, "a", 800))), [])
                intents = r.handle(Timer(500.5, "a", "cutoff"))
                self.assertEqual(dispatches(intents), [])
                self.assertTrue(r.requests["a"].committed)
                intents = r.handle(Step(510.1, ("r",)))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "local")])
                self.assertEqual(r.requests["a"].status, "dispatched")
                # Booked behind the step the engine runs first.
                self.assertGreater(r.gpu_free_ms, 520.0 + 90.0)

    def test_a_window_with_two_decodes_moves_the_plan_past_both(self) -> None:
        """A stall can deliver two decode steps' tokens in one window: the plan
        moves past both, and the prefill goes out at once."""
        for name in ("certified_commit",):
            with self.subTest(policy=name):
                r = run(name, SLOWER)
                self.load_resident_with_no_slack(r)
                r.handle(Arrival(500.0, "a", 800))
                r.handle(Timer(500.5, "a", "cutoff"))
                intents = r.handle(Step(520.2, ("r", "r")))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "local")])
                self.assertEqual(r.requests["r"].generated, 3)

    def test_a_step_split_across_windows_counts_once(self) -> None:
        """One decode step's tokens can reach the router in two windows; the plan
        counts the step once, from the tokens, and waits for the decode it needs,
        here on an engine that runs no step ahead of the router."""
        for name in ("certified_commit",):
            with self.subTest(policy=name):
                r = run(name, replace(SLOWER, steps_ahead=0))
                r.handle_batch([Arrival(0.0, "r", 1_000), Arrival(0.0, "s", 1_000)])
                r.handle_batch([FirstToken(500.0, "r"), FirstToken(500.0, "s")])
                r.handle(Arrival(500.0, "a", 800))
                r.handle(Timer(500.5, "a", "cutoff"))
                self.assertTrue(r.requests["a"].committed)
                self.assertEqual(dispatches(r.handle(Step(510.2, ("r",)))), [])
                self.assertEqual(dispatches(r.handle(Step(510.9, ("s",)))), [])
                intents = r.handle(Step(520.4, ("r", "s")))
                self.assertEqual(dispatches(intents), [Dispatch(("a",), "local")])

    def test_a_decode_in_the_window_that_ends_a_short_batch_counts_once(
        self,
    ) -> None:
        """The plan counted on a batch's passes leaving "r" at five tokens before
        "q" goes out. The batch took a pass fewer and ended at decode 7, and the
        window that ended it also held decode 8, so "r" holds four: the plan still
        owes it one decode."""
        policy = make_policy("certified_commit", replace(MODELED, mixed_batches=True))

        def resident(request_id: str, generated: int) -> RequestState:
            return RequestState(
                request_id=request_id,
                session_id=None,
                arrival_ms=0.0,
                prompt_tokens=10,
                cached_tokens=0,
                allowance=100,
                ttft_deadline_ms=100.0,
                cutoff_ms=math.inf,
                latest_local_ms=math.inf,
                status="resident",
                generated=generated,
                first_token_ms=0.0,
            )

        policy.plan, policy.plan_counts = [Prefill(("q",), 2)], {"r": 5}
        policy.plan_after, policy.plan_start = ("m",), None
        snapshot = Snapshot(
            now_ms=100.0,
            gpu_free_ms=100.0,
            residents=(resident("r", 4), resident("m", 2)),
            in_flight=(),
            decode_started_ms=None,
            waiting=(),
            kv_reserved=0,
            kv_in_use=0,
            kv_capacity=MODELED.kv_capacity_tokens,
            decodes=8,
            block_end_counts={},
            batch_end_decodes=7,
        )
        policy.catch_up(snapshot)
        policy.sync_plan(snapshot)
        self.assertEqual(policy.plan, [DECODE, Prefill(("q",), 2)])

    def test_no_dispatch_while_a_batch_member_still_prefills(self) -> None:
        """A chunked batch's members finish their prefills a chunk apart, and the
        engine would fit a new prompt into the last member's final chunk, delaying
        its first token: nothing more goes out until every member has one."""
        for name in (
            "greedy",
            "certified_commit",
        ):
            with self.subTest(policy=name):
                r = run(name)
                arrivals = [
                    Arrival(0.0, "a", 2_000, max_new_tokens=100),
                    Arrival(0.0, "b", 2_000, max_new_tokens=100),
                ]
                intents = r.handle_batch(arrivals)
                self.assertEqual(dispatches(intents), [Dispatch(("a", "b"), "local")])
                arrival = Arrival(10.0, "c", 1_000, max_new_tokens=100)
                self.assertEqual(dispatches(r.handle(arrival)), [])
                self.assertEqual(dispatches(r.handle(FirstToken(30.0, "a"))), [])
                intents = r.handle(FirstToken(50.0, "b"))
                self.assertEqual(dispatches(intents), [Dispatch(("c",), "local")])

    def test_a_certificate_counts_the_prefill_margin(self) -> None:
        """The commitment above, with a 350 ms prefill margin: both arrivals still
        fit a dedicated prefill, but no plan prefills "a" by its deadline while the
        resident keeps its pace, so "a" goes remote at its cutoff."""
        r = run("certified_commit", replace(SLOWER, margins_ms={"prefill": 350.0}))
        self.load_resident_with_no_slack(r)
        self.assertEqual(dispatches(r.handle(Arrival(500.0, "a", 800))), [])
        intents = r.handle(Timer(500.5, "a", "cutoff"))
        self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])
        self.assertFalse(r.requests["a"].committed)

    def test_without_a_certificate_the_cutoff_goes_remote(self) -> None:
        r = run("certified_commit")
        r.handle(Arrival(0.0, "r", 5_000))  # reserves 5,000 + 3,192 of 10,000
        r.handle(FirstToken(60.0, "r"))
        self.assertEqual(dispatches(r.handle(Arrival(100.0, "a", 1_000))), [])
        intents = r.handle(Timer(300.0, "a", "cutoff"))
        self.assertEqual(dispatches(intents), [Dispatch(("a",), "remote")])


def random_workload(seed: int) -> list[tuple[float, str, int, int]]:
    """Thirty requests over 400 ms, with outputs from one token: arrival, id, prompt
    tokens, output tokens."""
    rng = random.Random(seed)
    return [
        (round(rng.uniform(0, 400), 1), f"r{i}", rng.randint(5, 60))
        + (rng.randint(1, 30),)
        for i in range(30)
    ]


def burst_workload(seed: int) -> list[tuple[float, str, int, int]]:
    """Thirty short prompts over 150 ms, several of which often wait together and
    go out in one batch: arrival, id, prompt tokens, output tokens."""
    rng = random.Random(seed)
    return [
        (round(rng.uniform(0, 150), 1), f"r{i}", rng.randint(2, 30), rng.randint(1, 30))
        for i in range(30)
    ]


class ModeledEngines(unittest.TestCase):
    def test_every_local_token_comes_on_time_on_either_engine(self) -> None:
        """Random workloads of multi-pass prompts on an engine modeled on the
        profile. On a mixed engine, a resident that ends during a batch's passes
        hands its decode row to the prompts, which can then fill room the minimum
        chunk left empty, pay the batch overhead in an earlier pass, or finish in
        fewer passes than a plan counted on; on an engine that orders prompts by
        slot, the slots are random, prompt tokens may attend over the residents'
        KV, and a prompt's last tokens may run in passes of their own. Every token
        still comes on time, and every request is served, whether a mixed
        pass's decode rows cost a decode step or a calibrated mixed decode cost.
        The engine runs a step ahead of the router, as the profile says."""
        calibrated = replace(
            MODELED.step,
            mixed_decode_overhead_ms=2.0,
            mixed_decode_token_work_ms=0.5,
            mixed_decode_kv_attention_work_ms=1e-3,
        )
        for chunk, minimum, mixed, step, slots, beside, tails in (
            (16, 1, True, MODELED.step, False, 0.0, ()),
            (26, 1, True, MODELED.step, False, 0.0, ()),
            (26, 5, True, MODELED.step, False, 0.0, ()),
            (16, 1, True, calibrated, False, 0.0, ()),
            (26, 5, True, calibrated, False, 0.0, ()),
            (16, 1, False, MODELED.step, False, 0.0, ()),
            (26, 1, True, MODELED.step, True, 0.0, ()),
            (26, 5, True, MODELED.step, False, 2e-4, ()),
            (26, 1, True, MODELED.step, True, 2e-4, ()),
            (26, 1, True, MODELED.step, True, 2e-4, (10, 2)),
        ):
            profile = replace(
                MODELED,
                step=replace(step, mixed_attention_work_ms=beside),
                chunk_size_tokens=chunk,
                min_chunk_tokens=minimum,
                mixed_batches=mixed,
                slot_order=slots,
                tail_tokens=tails,
            )
            for seed in range(40):
                workload = random_workload(seed)
                for name in SLO_AWARE:
                    with self.subTest(
                        chunk=chunk,
                        minimum=minimum,
                        mixed=mixed,
                        calibrated=step.mixed_calibrated,
                        slots=slots,
                        beside=beside,
                        tails=tails,
                        seed=seed,
                        policy=name,
                    ):
                        engine = ModeledEngine(profile, name, workload, seed=seed)
                        served = engine.run()
                        self.assertEqual(engine.late_tokens(), {})
                        self.assertEqual(
                            {rid for _, rid, _, _ in workload},
                            {rid for rid, s in served.items() if s.route},
                        )

    def test_every_local_token_comes_on_time_two_steps_ahead(self) -> None:
        """As SGLang's overlap scheduler runs: the engine has formed the step after
        the one in flight by the time a step's tokens reach the router, and the
        plans start behind both."""
        for chunk, minimum, mixed in ((16, 1, True), (26, 5, True), (16, 1, False)):
            profile = replace(
                MODELED,
                chunk_size_tokens=chunk,
                min_chunk_tokens=minimum,
                mixed_batches=mixed,
                steps_ahead=2,
            )
            for seed in range(40):
                for name in SLO_AWARE:
                    with self.subTest(chunk=chunk, mixed=mixed, seed=seed, policy=name):
                        engine = ModeledEngine(profile, name, random_workload(seed))
                        engine.run()
                        self.assertEqual(engine.late_tokens(), {})

    def test_plans_that_start_at_the_boundary_run_late_on_an_engine_ahead(
        self,
    ) -> None:
        """Plans that count no step ahead of the router, as if the engine waited
        for each decision, meet an engine that runs one, and some tokens come
        late."""
        profile = replace(
            MODELED, chunk_size_tokens=26, mixed_batches=True, steps_ahead=0
        )
        late = 0
        for seed in range(40):
            for name in SLO_AWARE:
                engine = ModeledEngine(
                    profile, name, random_workload(seed), steps_ahead=1
                )
                engine.run()
                late += bool(engine.late_tokens())
        self.assertGreater(late, 0)

    def test_a_plan_counts_its_decodes_from_its_batchs_last_first_token(
        self,
    ) -> None:
        """r2 and r5 go out together; r2 finishes prefilling a pass before r5,
        which then completes with its first token and leaves at once. The plan
        still counts its decodes from r5's first token, the batch's last, so r0
        gets every token on time."""
        profile = replace(
            MODELED, chunk_size_tokens=16, min_chunk_tokens=1, mixed_batches=True
        )
        workload = [
            (11.7, "r3", 28, 20),
            (25.1, "r0", 41, 27),
            (25.3, "r4", 54, 24),
            (84.1, "r2", 12, 25),
            (84.2, "r5", 6, 1),
            (126.3, "r1", 11, 18),
        ]
        engine = ModeledEngine(profile, "certified_commit", workload)
        engine.run()
        self.assertEqual(engine.late_tokens(), {})

    def test_plans_in_the_order_sent_run_late_on_an_engine_that_orders_by_slot(
        self,
    ) -> None:
        """Without the rule that several prompts must share one pass, plans that
        put them across passes in the order sent, every first token in the last,
        meet an engine that takes them in slot order and finishes one earlier: it
        sits through the pass after with no slack, and its next token comes late.
        With the rule, none does."""
        for rule, some_late in ((False, True), (True, False)):
            profile = replace(
                MODELED, chunk_size_tokens=26, mixed_batches=True, slot_order=rule
            )
            late = 0
            for seed in range(40):
                for name in SLO_AWARE:
                    engine = ModeledEngine(
                        profile, name, burst_workload(seed), slot_order=True, seed=seed
                    )
                    engine.run()
                    late += bool(engine.late_tokens())
            self.assertEqual(late > 0, some_late)

    def test_a_timer_due_before_its_arrival_fires_then_and_no_earlier(self) -> None:
        """A provider too slow for the TTFT budget puts every cutoff before its
        arrival. The timer fires as the request arrives, at that time: the
        modeled clock never runs back to when the timer was due, so the Router's
        events come in order, every request is served, and every local token
        still comes on time."""
        slow = replace(MODELED, provider=replace(MODELED.provider, ttft_fixed_ms=150.0))
        for seed in range(10):
            workload = random_workload(seed)
            for name in (*SLO_AWARE, "fcfs_cutoff"):
                with self.subTest(seed=seed, policy=name):
                    engine = ModeledEngine(slow, name, workload)
                    times: list[float] = []
                    handle_batch = engine.router.handle_batch

                    def heard(events, handle_batch=handle_batch, times=times):
                        times.extend(event.now_ms for event in events)
                        return handle_batch(events)

                    engine.router.handle_batch = heard
                    served = engine.run()
                    self.assertTrue(
                        any(
                            state.cutoff_ms < state.arrival_ms
                            for state in engine.router.requests.values()
                        )
                    )
                    self.assertEqual(times, sorted(times))
                    self.assertGreaterEqual(times[0], min(at for at, *_ in workload))
                    self.assertEqual(
                        {rid for _, rid, _, _ in workload},
                        {rid for rid, s in served.items() if s.route},
                    )
                    if name in SLO_AWARE:
                        self.assertEqual(engine.late_tokens(), {})


class PrefillBlocks(unittest.TestCase):
    MIXED = replace(MODELED, mixed_batches=True, chunk_size_tokens=64)

    @staticmethod
    def state(request_id: str, prompt: int, deadline_ms: float) -> RequestState:
        return RequestState(
            request_id=request_id,
            session_id=None,
            arrival_ms=0.0,
            prompt_tokens=prompt,
            cached_tokens=0,
            allowance=100,
            ttft_deadline_ms=deadline_ms,
            cutoff_ms=math.inf,
            latest_local_ms=math.inf,
        )

    def test_a_member_that_would_finish_mid_block_makes_the_block_late(self) -> None:
        """The block's short prompt "a" would finish in its first pass and decode in
        the passes after, which the long prompt "b" makes slower than a TPOT.
        Paced from its first token, "a" would have no slack for them, however late
        its deadline and however far ahead resident "r" is: the block is late.
        Alone, each prompt gets its first token with its block's last pass, and
        its block is on time."""
        passes = self.MIXED.block([(10, 100)], [(20, 0), (200, 0)])
        self.assertEqual(passes[0].finished, (0,))
        self.assertGreater(passes[1].end_ms - passes[0].end_ms, self.MIXED.slo.tpot_ms)
        table = {
            "r": self.state("r", 10, 1e6),
            "a": self.state("a", 20, 1e6),
            "b": self.state("b", 200, 1e6),
        }
        # "r" has decoded 100 tokens in a second, far ahead of its pace.
        resident = [("r", 100, 0.0)]
        planner = Planner(self.MIXED)
        together = planner.prefill_block(table, 1_000.0, resident, ["a", "b"])
        self.assertFalse(together.on_time)
        for member in ("a", "b"):
            with self.subTest(member=member):
                block = planner.prefill_block(table, 1_000.0, resident, [member])
                self.assertTrue(block.on_time)
                self.assertEqual(
                    block.residents,
                    [("r", 100 + block.decodes, 0.0), (member, 1, block.end_ms)],
                )

    def test_a_block_with_no_prompts_ends_where_it_starts(self) -> None:
        """With nothing to prefill, a block takes no passes on either engine: it is
        on time, and its resident is as it was."""
        table = {"r": self.state("r", 10, 1e6)}
        resident = [("r", 100, 0.0)]
        for profile in (self.MIXED, replace(self.MIXED, mixed_batches=False)):
            with self.subTest(mixes=profile.mixes):
                block = Planner(profile).prefill_block(table, 1_000.0, resident, [])
                self.assertEqual(
                    (block.end_ms, block.residents, block.on_time, block.decodes),
                    (1_000.0, resident, True, 0),
                )


class PlanningShortcuts(unittest.TestCase):
    """The planner's two shortcuts against the checks they stand for, on random
    states whose decode steps slow with rows and KV."""

    STEP = replace(
        MODELED.step, decode_token_work_ms=0.05, decode_kv_attention_work_ms=1e-3
    )

    @staticmethod
    def residents(rng: random.Random, tpot_ms: float, slack_ms: tuple[float, float]):
        """Up to 30 residents at time zero, some past their 100-token allowance,
        each with its next target as far off as a draw from slack_ms."""
        table = {}
        planned = []
        for index in range(rng.randint(1, 30)):
            name = f"r{index}"
            table[name] = PrefillBlocks.state(name, rng.randint(5, 400), 1e9)
            generated = rng.randint(1, 150)
            planned.append(
                (name, generated, rng.uniform(*slack_ms) - generated * tpot_ms)
            )
        return table, planned

    def test_pacing_holds_at_every_decode_when_the_check_passes(self) -> None:
        """drain_on_pace checks each resident's next decode and its last before
        its allowance, or the earliest next target alone when no decode outlasts a
        TPOT. Replaying every decode through the allowances, a step at a time,
        finds every token on pace exactly when the check passes."""
        # Steeper in KV, so that the last decodes of the larger states outlast
        # the 20 ms TPOT.
        steeper = replace(self.STEP, decode_kv_attention_work_ms=3e-3)
        for tpot_ms in (20.0, 200.0):
            profile = replace(
                MODELED, step=steeper, slo=replace(MODELED.slo, tpot_ms=tpot_ms)
            )
            planner = Planner(profile)
            passed = shortcuts = 0
            for seed in range(300):
                table, planned = self.residents(
                    random.Random(seed), tpot_ms, (-5.0, 60.0)
                )
                count = len(planned)
                kv = sum(table[i].prompt_tokens - 1 + k for i, k, _ in planned)
                limit = sum(
                    table[i].prompt_tokens - 1 + max(table[i].allowance - 1, k)
                    for i, k, _ in planned
                )
                now_ms = 0.0
                on_pace = True
                for step in range(max(table[i].allowance for i, _, _ in planned)):
                    now_ms += planner.decode_duration_ms(
                        count, min(kv + count * step, limit)
                    )
                    on_pace &= all(
                        now_ms <= first_ms + (k + step) * tpot_ms + 1e-6
                        for i, k, first_ms in planned
                        if step < max(1, table[i].allowance - k)
                    )
                with self.subTest(tpot_ms=tpot_ms, seed=seed):
                    self.assertEqual(
                        planner.drain_on_pace(table, 0.0, planned), on_pace
                    )
                passed += on_pace
                shortcuts += planner.decode_duration_ms(count, limit) <= tpot_ms
            # Both outcomes occur, and at the 20 ms TPOT both ways of checking:
            # only some states' last decodes fit it.
            self.assertTrue(0 < passed < 300)
            self.assertTrue(
                shortcuts == 300 if tpot_ms == 200.0 else 0 < shortcuts < 300
            )

    def test_the_batch_search_finds_what_trying_each_prefix_in_turn_finds(
        self,
    ) -> None:
        """On an engine that prefills first, batch_size doubles the prefix and
        bisects, since a longer batch is never easier. Trying each prefix in turn
        finds the same batch, whether pacing, a deadline, KV, or the running cap
        ends it."""
        profile = replace(
            MODELED, step=self.STEP, max_running_requests=36, kv_capacity_tokens=9_000
        )
        planner = Planner(profile)
        sizes = set()
        for seed in range(400):
            rng = random.Random(seed)
            table, planned = self.residents(rng, profile.slo.tpot_ms, (20.0, 900.0))
            queue = []
            for index in range(rng.randint(1, 14)):
                name = f"q{index}"
                deadline_ms = rng.uniform(60.0, 900.0)
                table[name] = PrefillBlocks.state(name, rng.randint(5, 40), deadline_ms)
                queue.append((deadline_ms, name))
            reserved = sum(
                table[i].prompt_tokens + max(table[i].allowance, k)
                for i, k, _ in planned
            )
            in_turn = 0
            added = 0
            for size, (_, name) in enumerate(queue, 1):
                added += table[name].prompt_tokens + table[name].allowance
                block = planner.prefill_block(
                    table, 0.0, planned, [i for _, i in queue[:size]], planned=True
                )
                if (
                    len(planned) + size > profile.max_running_requests
                    or reserved + added > profile.kv_capacity_tokens
                    or not block.on_time
                    or not planner.drain_on_pace(table, block.end_ms, block.residents)
                ):
                    break
                in_turn = size
            with self.subTest(seed=seed):
                self.assertEqual(
                    planner.batch_size(table, 0.0, planned, reserved, queue), in_turn
                )
            sizes.add(in_turn)
        # The cases cover empty, partial, and whole queues.
        self.assertGreater(len(sizes), 6)


if __name__ == "__main__":
    unittest.main()
