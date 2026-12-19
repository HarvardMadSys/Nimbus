"""The profile's formulas and file: prefill and decode durations, a mixed engine's
passes in whole KV pages, at split points, and in slot order, and their bound, which
every completion pattern meets, SLO budgets and outcomes, the output allowance, the
requests an engine's context holds beside the model's, the provider's line and
prices, and the margins plans add."""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace

from llm_nimbus.engine_model import block_ends
from llm_nimbus.profile import Pass, Profile, Provider, StepModel
from llm_nimbus.scoring import slo_outcome
from llm_nimbus.tests.fixtures import CHAT_SLO, CODING_SLO, PROFILE

STEP = StepModel(
    prefill_batch_overhead_ms=10.0,
    prefill_token_work_ms=0.01,
    prefill_attention_work_ms=1e-6,
    decode_step_overhead_ms=5.0,
    decode_token_work_ms=0.1,
    decode_kv_attention_work_ms=1e-4,
    prefill_chunk_overhead_ms=2.0,
    prefill_request_ms=3.0,
    prefill_cached_token_ms=1e-3,
    mixed_attention_work_ms=1e-5,
)
# The same, with the mixed decode cost calibrated on an engine that mixes.
MIXED_STEP = replace(
    STEP,
    mixed_decode_overhead_ms=1.0,
    mixed_decode_token_work_ms=0.05,
    mixed_decode_kv_attention_work_ms=5e-5,
)


class StepModelDurations(unittest.TestCase):
    def test_a_prefill_computes_the_uncached_tokens_and_reloads_the_rest(self) -> None:
        self.assertAlmostEqual(
            STEP.prefill_work_ms(1_000, 600),
            0.01 * 400 + 1e-6 * (1_000**2 - 600**2) + 1e-3 * 600,
        )
        # A full hit still computes the last token.
        self.assertAlmostEqual(
            STEP.prefill_work_ms(1_000, 1_000),
            0.01 * 1 + 1e-6 * (1_000**2 - 999**2) + 1e-3 * 999,
        )

    def test_a_batch_adds_its_overhead_per_prompt_costs_and_extra_chunks(
        self,
    ) -> None:
        prompts = [(3_000, 0), (2_000, 500)]
        work = STEP.prefill_work_ms(3_000, 0) + STEP.prefill_work_ms(2_000, 500)
        # 4,500 computed tokens take three 2,048-token chunks, two past the first.
        self.assertAlmostEqual(
            STEP.prefill_batch_ms(prompts, chunk_size=2_048),
            10.0 + 2 * 3.0 + work + 2 * 2.0,
        )
        self.assertAlmostEqual(STEP.prefill_batch_ms(prompts), 10.0 + 2 * 3.0 + work)
        self.assertEqual(STEP.prefill_batch_ms([]), 0.0)

    def test_a_pass_pays_the_chunk_overhead_once_whatever_it_leaves_unfinished(
        self,
    ) -> None:
        # Two prompts stop short in one pass, as where llama.cpp splits off their
        # last tokens: 40 tokens and a first piece's 3 ms each, and one 2 ms chunk
        # overhead for the pass.
        pieces = 2 * (0.01 * 40 + 1e-6 * 40**2 + 3.0)
        self.assertAlmostEqual(
            STEP.pieces_ms([(100, 0, 0, 40), (100, 0, 0, 40)]), pieces + 2.0
        )
        # A pass that also finishes a prompt pays the 10 ms batch overhead besides.
        self.assertAlmostEqual(
            STEP.pieces_ms([(40, 0, 0, 40), (100, 0, 0, 40)]), pieces + 10.0 + 2.0
        )

    def test_a_decode_step_grows_with_residents_and_attended_kv(self) -> None:
        self.assertAlmostEqual(
            STEP.decode_step_ms(8, 20_000), 5.0 + 0.1 * 8 + 1e-4 * 20_000
        )

    def test_each_duration_is_its_terms_under_the_coefficients(self) -> None:
        """Calibration fits the coefficients to the terms, so the terms must give
        back every duration the planner computes."""
        rng = random.Random(0)
        for _ in range(200):
            prompts = [
                (p, rng.randint(0, p))
                for p in (rng.randint(1, 5_000) for _ in range(rng.randint(1, 4)))
            ]
            chunk = rng.choice([None, 512, 2_048])
            self.assertAlmostEqual(
                STEP.duration_ms(STEP.prefill_batch_terms(prompts, chunk)),
                STEP.prefill_batch_ms(prompts, chunk),
            )
            pieces = []
            for prompt, cached in prompts:
                work = STEP.computed_tokens(prompt, cached)
                done = rng.randint(0, work - 1)
                pieces.append((prompt, cached, done, rng.randint(1, work - done)))
            self.assertAlmostEqual(
                STEP.duration_ms(STEP.pieces_terms(pieces)), STEP.pieces_ms(pieces)
            )
            residents, kv = rng.randint(0, 64), rng.randint(0, 100_000)
            self.assertAlmostEqual(
                STEP.duration_ms(STEP.decode_terms(residents, kv)),
                STEP.decode_step_ms(residents, kv),
            )
            for step in (STEP, MIXED_STEP):
                self.assertAlmostEqual(
                    step.duration_ms(step.mixed_decode_counts(residents, kv)),
                    step.mixed_decode_ms(residents, kv),
                )
            tokens = rng.randint(0, 2_048)
            self.assertAlmostEqual(
                STEP.duration_ms(STEP.mixed_attention_terms(tokens, kv)),
                STEP.mixed_attention_ms(tokens, kv),
            )


# llama.cpp's on a DGX Spark, in shape: a decode step measured by resident count,
# which rises to 8 residents, drops at 9, and rises more slowly after.
ROWS_STEP = replace(
    MIXED_STEP,
    decode_rows_ms=((1, 12.0), (4, 26.0), (8, 40.0), (9, 36.0), (16, 46.0), (64, 80.0)),
)


class DecodeStepsByResidentCount(unittest.TestCase):
    def test_a_step_is_read_off_the_points_and_the_kv_is_added(self) -> None:
        """At a point, its cost; between two, on their line; past either end, on
        the nearest pair's; and the overhead and work per resident are not read."""
        kv_ms = ROWS_STEP.decode_kv_attention_work_ms
        for residents, fixed in ((1, 12.0), (8, 40.0), (9, 36.0), (64, 80.0)):
            self.assertAlmostEqual(ROWS_STEP.decode_step_ms(residents, 0), fixed)
        self.assertAlmostEqual(ROWS_STEP.decode_step_ms(6, 0), 33.0)
        self.assertAlmostEqual(ROWS_STEP.decode_step_ms(40, 0), 63.0)
        self.assertAlmostEqual(ROWS_STEP.decode_step_ms(0, 0), 12.0 - 14.0 / 3)
        self.assertAlmostEqual(ROWS_STEP.decode_step_ms(112, 0), 114.0)
        self.assertAlmostEqual(
            ROWS_STEP.decode_step_ms(12, 50_000),
            ROWS_STEP.decode_step_ms(12, 0) + kv_ms * 50_000,
        )
        self.assertAlmostEqual(STEP.decode_rows_fixed_ms(4), 5.0 + 0.1 * 4)

    def test_a_planned_step_never_shortens_as_residents_are_added(self) -> None:
        """A plan is checked with every resident decoding, and one that ends must
        not lengthen a step it planned, so a planned step is the longest of at most
        that many residents: the step itself wherever it rises, as on a line."""
        profile = replace(PROFILE, step=ROWS_STEP, margins_ms={"decode": 2.0})
        planned = [profile.decode_ms(n, 1_000) for n in range(1, 65)]
        self.assertEqual(planned, sorted(planned))
        for n in range(1, 65):
            self.assertGreaterEqual(
                profile.decode_ms(n, 1_000), ROWS_STEP.decode_step_ms(n, 1_000) + 2.0
            )
        kv = ROWS_STEP.decode_kv_attention_work_ms * 1_000
        # From 9 residents the step at 8 stands, until the points pass it.
        self.assertAlmostEqual(profile.decode_ms(9, 1_000), 40.0 + kv + 2.0)
        self.assertAlmostEqual(profile.decode_ms(11, 1_000), 40.0 + kv + 2.0)
        self.assertAlmostEqual(profile.decode_ms(16, 1_000), 46.0 + kv + 2.0)
        self.assertAlmostEqual(
            replace(PROFILE, step=STEP).decode_ms(9, 1_000),
            STEP.decode_step_ms(9, 1_000) + PROFILE.margins_ms.get("decode", 0.0),
        )

    def test_a_decode_step_in_a_passs_place_costs_at_most_the_gap_more(self) -> None:
        """The gap bounds a decode step of any count up to the rows over the same
        rows' decoding in a mixed pass, on a line as by the points."""
        for step in (MIXED_STEP, ROWS_STEP, STEP):
            for rows in (1, 5, 8, 9, 12, 40):
                for kv in (0, 30_000):
                    gap = step.decode_gap_ms(rows, kv)
                    self.assertGreaterEqual(gap, 0.0)
                    for count in range(1, rows + 1):
                        self.assertGreaterEqual(
                            gap + 1e-9,
                            step.decode_step_ms(count, kv)
                            - step.mixed_decode_ms(count, kv),
                        )
        # On a line the gap is the coefficients' difference, as before the points.
        overhead, row, kv_ms = MIXED_STEP.mixed_decode_terms()
        self.assertAlmostEqual(
            MIXED_STEP.decode_gap_ms(12, 30_000),
            (MIXED_STEP.decode_step_overhead_ms - overhead)
            + (MIXED_STEP.decode_token_work_ms - row) * 12
            + (MIXED_STEP.decode_kv_attention_work_ms - kv_ms) * 30_000,
        )

    def test_the_points_round_trip_and_stay_out_of_a_file_without_them(self) -> None:
        with_points = replace(PROFILE, step=ROWS_STEP)
        self.assertEqual(Profile.from_json(with_points.to_json()), with_points)
        self.assertIn("decode_rows_ms", with_points.to_json())
        self.assertNotIn("decode_rows_ms", replace(PROFILE, step=STEP).to_json())


class MixedPasses(unittest.TestCase):
    """A mixed engine's passes: each decodes every resident, and the rest of the
    chunk size goes to prompt pieces."""

    # Two residents leave 24 tokens a pass. A decode row costs more than a prompt
    # token, as on long-context models, so a resident that ends lets prompt work
    # in for free, except where it fills room the minimum chunk left empty.
    MIXED = Profile(
        name="mixed",
        workload="chat",
        step=StepModel(
            prefill_batch_overhead_ms=0.0,
            prefill_token_work_ms=0.05,
            prefill_attention_work_ms=0.0,
            decode_step_overhead_ms=5.0,
            decode_token_work_ms=0.2,
            decode_kv_attention_work_ms=0.0,
        ),
        slo=CHAT_SLO,
        provider=PROFILE.provider,
        kv_capacity_tokens=200_000,
        context_tokens=8_192,
        chunk_size_tokens=26,
        mixed_batches=True,
        min_chunk_tokens=5,
    )

    def test_a_prompt_alone_costs_its_prefill_on_either_engine(self) -> None:
        mixed = replace(PROFILE, step=STEP, chunk_size_tokens=100, mixed_batches=True)
        for profile in (mixed, replace(mixed, mixed_batches=False)):
            with self.subTest(mixed=profile.mixes):
                passes = profile.block([], [(250, 50)])
                self.assertEqual(len(passes), 2 if profile.mixes else 1)
                self.assertAlmostEqual(
                    passes[-1].end_ms, profile.prefill_ms([(250, 50)])
                )

    def test_each_pass_decodes_the_residents_beside_the_prompt_pieces(self) -> None:
        # Pass 1 takes 24 tokens of "a" and decodes both residents: 1.2 + 5.4 ms.
        # Pass 2 finishes "a" with 20 tokens, which leaves 4, below the 5-token
        # minimum chunk, so "b" starts in pass 3.
        passes = self.MIXED.block([(5, 1), (5, 1)], [(44, 0), (30, 0)])
        self.assertEqual([p.finished for p in passes], [(), (0,), (), (1,)])
        self.assertAlmostEqual(passes[0].end_ms, 6.6)

    def test_a_pass_allows_for_the_chunk_a_completion_lets_in(self) -> None:
        # A resident that ends in pass 1 leaves 25 tokens of room in pass 2: "a"
        # finishes with 20 and "b" takes 5, so pass 2 ends at 6.6 + 1.25 + 5.2 ms,
        # later than the 13 ms of the plan.
        passes = self.MIXED.block([(5, 1), (5, 1)], [(44, 0), (30, 0)])
        self.assertGreaterEqual(passes[1].end_ms, 6.6 + 1.25 + 5.2 - 1e-9)

    def test_a_planned_block_allows_for_residents_that_end_before_it(self) -> None:
        # Sent now, the resident decodes in pass 1, which leaves 25 tokens, so the
        # 26-token prompt finishes in pass 2. Planned ahead, the resident may be
        # gone, and pass 1 then finishes the prompt and pays the 10 ms batch
        # overhead: 26 * 0.05 + 10 ms.
        profile = replace(
            self.MIXED, step=replace(self.MIXED.step, prefill_batch_overhead_ms=10.0)
        )
        sent = profile.block([(5, 1)], [(26, 0)])
        planned = profile.block([(5, 1)], [(26, 0)], planned=True)
        self.assertLess(sent[0].end_ms, 26 * 0.05 + 10)
        self.assertGreaterEqual(planned[0].end_ms, 26 * 0.05 + 10 - 1e-9)

    def test_a_calibrated_mixed_decode_cost_replaces_the_decode_step(self) -> None:
        # Pass 1 takes 24 tokens of "a", 1.2 ms, and decodes both residents at the
        # calibrated 1 + 2 * 0.1 ms plus the mixed margin, rather than a 5.4 ms
        # decode step plus the decode margin.
        profile = replace(
            self.MIXED,
            step=replace(
                self.MIXED.step,
                mixed_decode_overhead_ms=1.0,
                mixed_decode_token_work_ms=0.1,
                mixed_decode_kv_attention_work_ms=0.0,
            ),
            margins_ms={"mixed": 0.5, "decode": 3.0},
        )
        passes = profile.block([(5, 1), (5, 1)], [(44, 0), (30, 0)])
        self.assertAlmostEqual(passes[0].end_ms, 1.2 + 1.2 + 0.5)
        uncalibrated = replace(profile, step=self.MIXED.step)
        passes = uncalibrated.block([(5, 1), (5, 1)], [(44, 0), (30, 0)])
        self.assertAlmostEqual(passes[0].end_ms, 1.2 + 5.4 + 3.0)

    def test_a_pass_takes_whole_pages_as_sglang_does(self) -> None:
        # One resident leaves 255 tokens of a 256-token chunk. A 255-token prompt
        # needs four 64-token pages, so it starts with the three that fit and
        # finishes in the next pass, which a started prompt fills as far as it can.
        # A whole prompt still takes its whole pages, so a second one cuts short.
        profile = replace(
            self.MIXED, chunk_size_tokens=256, min_chunk_tokens=1, page_size=64
        )
        self.assertEqual(profile.pass_pieces([(255, 0, 0)], 255), [192])
        self.assertEqual(profile.pass_pieces([(63, 192, 0)], 255), [63])
        self.assertEqual(profile.pass_pieces([(808, 192, 0)], 255), [255])
        self.assertEqual(
            profile.pass_pieces([(100, 0, 0), (100, 0, 0)], 255), [100, 64]
        )
        passes = profile.block([(5, 1)], [(255, 0)])
        self.assertEqual([p.finished for p in passes], [(), (0,)])

    def test_a_pass_the_prompts_can_do_without_allows_for_a_decode_step_instead(
        self,
    ) -> None:
        # Two residents leave 14 tokens a pass, so a 29-token prompt takes three
        # passes, planned to end at 10.6, 21.2, and 26.6 ms, the second allowing
        # 0.4 ms for the token a resident ending in pass 1 lets in. The prompt
        # then finishes in pass 2, and the engine runs a 12 ms decode step in pass
        # 3's place, 7 ms more than the 5 ms of calibrated decode rows it planned.
        step = StepModel(
            prefill_batch_overhead_ms=0.0,
            prefill_token_work_ms=0.4,
            prefill_attention_work_ms=0.0,
            decode_step_overhead_ms=12.0,
            decode_token_work_ms=0.0,
            decode_kv_attention_work_ms=0.0,
            mixed_decode_overhead_ms=5.0,
            mixed_decode_token_work_ms=0.0,
            mixed_decode_kv_attention_work_ms=0.0,
        )
        profile = replace(
            self.MIXED, step=step, chunk_size_tokens=16, min_chunk_tokens=1
        )
        passes = profile.block([(10, 1), (10, 1)], [(29, 0)])
        self.assertEqual([p.finished for p in passes], [(), (), (0,)])
        self.assertAlmostEqual(passes[1].end_ms, 21.6)
        self.assertAlmostEqual(passes[2].end_ms, 26.6 + 7.0)
        # The second resident ends in pass 1: the decode step ends at the bound.
        real = block_ends(profile, [(10, 1), (10, 1)], [(29, 0)], [None, 1], 3)
        self.assertEqual([round(x, 9) for x in real], [10.6, 21.6, 33.6])

    def test_every_completion_pattern_ends_each_pass_by_its_bound(self) -> None:
        """Residents end at random passes, and before the block too when it is
        planned ahead. Each pass the engine runs, and each decode step it runs in
        the place of a pass the prompts no longer need, ends by that pass's bound,
        whatever the step model's terms, whether its mixed decode cost is
        calibrated, and whatever the KV page, or, as on llama.cpp, with prompts
        taken in slot order, a prompt's last tokens split off, and prompt tokens
        attending over the residents' KV."""
        rng = random.Random(7)
        for case in range(600):
            mixed = rng.choice(
                [None, (2.0, 0.5, 1e-3), (0.5, 0.1, 0.0), (1.0, 3.0, 2e-3)]
            )
            step = StepModel(
                prefill_batch_overhead_ms=rng.choice([0.0, 10.0]),
                prefill_token_work_ms=rng.choice([1.0, 0.05]),
                prefill_attention_work_ms=rng.choice([0.0, 2e-3]),
                decode_step_overhead_ms=rng.choice([5.0, 12.0]),
                decode_token_work_ms=rng.choice([0.0, 2.0]),
                decode_kv_attention_work_ms=rng.choice([0.0, 1e-3]),
                prefill_chunk_overhead_ms=rng.choice([0.0, 2.0]),
                prefill_request_ms=rng.choice([0.0, 3.0]),
                prefill_cached_token_ms=rng.choice([0.0, 0.2]),
                mixed_decode_overhead_ms=None if mixed is None else mixed[0],
                mixed_decode_token_work_ms=None if mixed is None else mixed[1],
                mixed_decode_kv_attention_work_ms=None if mixed is None else mixed[2],
            )
            profile = replace(
                self.MIXED,
                step=step,
                chunk_size_tokens=rng.choice([8, 16, 26, 40]),
                min_chunk_tokens=rng.choice([1, 2, 5]),
                page_size=rng.choice([1, 1, 4]),
            )
            if rng.random() < 0.5:
                profile = replace(
                    profile,
                    step=replace(
                        step, mixed_attention_work_ms=rng.choice([1e-4, 1e-3])
                    ),
                    page_size=1,
                    slot_order=True,
                    tail_tokens=rng.choice([(), (6, 2), (10,), (12, 4)]),
                )
            residents = [
                (rng.randint(5, 60), rng.randint(1, 20))
                for _ in range(rng.randint(1, 6))
            ]
            prompts = [rng.randint(5, 60) for _ in range(rng.randint(1, 3))]
            batch = [(prompt, rng.choice([0, prompt // 2])) for prompt in prompts]
            planned = rng.random() < 0.5
            plan = profile.block(residents, batch, planned=planned)
            if math.isinf(plan[-1].end_ms):
                continue
            ends = [
                rng.choice([None, *range(0 if planned else 1, len(plan) + 1)])
                for _ in residents
            ]
            real = block_ends(profile, residents, batch, ends, len(plan))
            if real is None:
                continue
            with self.subTest(case=case):
                for bound, end_ms in zip(plan, real):
                    self.assertLessEqual(end_ms, bound.end_ms + 1e-9)

    def test_prompt_tokens_attend_over_the_residents_kv(self) -> None:
        """On llama.cpp, a mixed pass's prompt tokens attend over every sequence's
        cells, so a pass beside long residents costs more than its decode step:
        pass 1 of "a" takes 24 tokens beside two residents holding 5 KV tokens
        each, or 1,005."""
        profile = replace(
            self.MIXED, step=replace(self.MIXED.step, mixed_attention_work_ms=1e-4)
        )
        short = profile.block([(5, 1), (5, 1)], [(44, 0)])[0].end_ms
        long = profile.block([(1_005, 1), (1_005, 1)], [(44, 0)])[0].end_ms
        self.assertAlmostEqual(short, 6.6 + 1e-4 * 24 * 10)
        self.assertAlmostEqual(long, 6.6 + 1e-4 * 24 * 2_010)

    def test_a_prompt_stops_where_the_engine_splits_off_its_last_tokens(self) -> None:
        """llama.cpp ends a prompt's pieces 6 and 2 tokens before its end, to save
        context checkpoints, and gives the rest of the pass to the next prompt."""
        split = replace(self.MIXED, tail_tokens=(6, 2))
        self.assertEqual(split.pass_pieces([(20, 0, 0), (30, 0, 0)], 24), [14, 10])
        self.assertEqual(split.pass_pieces([(6, 0, 0), (30, 0, 0)], 24), [4, 20])
        # Beside two residents, 44 tokens take 24, then 14, 4, and the last 2.
        passes = split.block([(5, 1), (5, 1)], [(44, 0)])
        self.assertEqual([p.finished for p in passes], [(), (), (), (0,)])
        # Prompts whose pieces never fill a pass take them in any slot order.
        slots = replace(split, slot_order=True)
        batch = [(10, 0), (12, 0)]
        self.assertEqual(slots.block([(5, 1)], batch), split.block([(5, 1)], batch))
        self.assertEqual(
            slots.block([(5, 1)], [(30, 0), (12, 0)]), [Pass(math.inf, (0, 1))]
        )

    def test_a_freed_row_can_bring_a_split_into_an_earlier_pass(self) -> None:
        # Two residents leave 24 tokens a pass, and the prompt's last 6 tokens run
        # in a piece of their own: its 55 take 24, 24, the 1 left before the split,
        # and the last 6. A resident that ends in pass 1 lets pass 2 take 25 and
        # reach the split, so pass 3 takes the last 6 in room the plan left empty.
        profile = replace(
            self.MIXED,
            step=replace(self.MIXED.step, prefill_token_work_ms=1.0),
            tail_tokens=(6,),
        )
        plan = profile.block([(5, 1), (5, 1)], [(55, 0)])
        self.assertEqual([p.finished for p in plan], [(), (), (), (0,)])
        real = block_ends(profile, [(5, 1), (5, 1)], [(55, 0)], [1, None], 4)
        self.assertAlmostEqual(real[2], 29.4 + 30.2 + 11.2)
        for bound, end_ms in zip(plan, real):
            self.assertLessEqual(end_ms, bound.end_ms + 1e-9)

    def test_an_engine_that_orders_prompts_by_slot_runs_one_prompt_past_a_pass(
        self,
    ) -> None:
        """llama.cpp fills each pass in slot order, which the router does not
        choose, so a batch of several prompts must fit its first pass."""
        slots = replace(self.MIXED, slot_order=True)
        # Two prompts that take four passes: which goes first decides them.
        self.assertEqual(
            slots.block([(5, 1), (5, 1)], [(44, 0), (30, 0)]), [Pass(math.inf, (0, 1))]
        )
        # Prompts that share one pass finish together, whatever their order, and a
        # prompt alone has no order.
        for batch in ([(10, 0), (12, 0)], [(80, 0)]):
            self.assertEqual(
                slots.block([(5, 1)], batch), self.MIXED.block([(5, 1)], batch)
            )

    def test_calibration_terms_time_a_batch_as_its_passes_do(self) -> None:
        """The terms of a batch sent to an idle engine give its last pass's end
        without the prefill margin: one prompt over several passes, prompts that
        share a pass, and prompts where the first decodes while the second
        finishes, on either engine."""
        mixed = replace(
            PROFILE,
            step=STEP,
            chunk_size_tokens=100,
            mixed_batches=True,
            margins_ms={"prefill": 7.0},
        )
        for profile in (mixed, replace(mixed, mixed_batches=False)):
            for batch in ([(250, 50)], [(40, 0), (30, 10)], [(250, 0), (90, 0)]):
                with self.subTest(mixed=profile.mixes, batch=batch):
                    end_ms = profile.block([], batch)[-1].end_ms - 7.0
                    terms = profile.block_terms(batch)
                    self.assertAlmostEqual(STEP.duration_ms(terms), end_ms)
        # The 250-token prompt finishes in pass 3, and decodes in pass 4 beside the
        # last 40 tokens of the 90.
        terms = mixed.block_terms([(250, 0), (90, 0)])
        self.assertEqual(
            (terms["prefill_chunk_overhead_ms"], terms["decode_token_work_ms"]), (3, 1)
        )
        # The 250-token prompt decodes in the three passes that finish a 300-token
        # one, unless its stream ends first: after two with 3 tokens, none with 1.
        for output, decodes in ((None, 3), (3, 2), (1, 0)):
            terms = mixed.block_terms([(250, 0), (300, 0)], output)
            self.assertEqual(terms["decode_step_overhead_ms"], decodes, output)


class Slos(unittest.TestCase):
    def test_a_ttft_budget_grows_past_its_threshold(self) -> None:
        self.assertEqual(CHAT_SLO.ttft_budget_ms(3_000), 500.0)
        self.assertAlmostEqual(CHAT_SLO.ttft_budget_ms(14_000), 500.0 + 0.09 * 10_000)
        self.assertEqual(CODING_SLO.ttft_budget_ms(15_000), 2_000.0)
        self.assertAlmostEqual(
            CODING_SLO.ttft_budget_ms(115_000), 2_000.0 + 0.152 * 100_000
        )

    def test_token_k_is_due_k_minus_one_tpots_after_the_first_token(self) -> None:
        self.assertEqual(CHAT_SLO.token_due_ms(1_000.0, 1), 1_000.0)
        self.assertEqual(CHAT_SLO.token_due_ms(1_000.0, 11), 1_500.0)

    def test_tpot_is_the_mean_from_the_first_token_to_the_last(self) -> None:
        # The first token comes at 100 ms, long before its 500 ms deadline, which
        # banks nothing, and the second after a 400 ms stall. Three tokens cannot
        # average the stall out at a 50 ms TPOT: the last comes 310 ms after it is
        # due. Eleven can.
        stalled = [100.0, 500.0, 510.0]
        self.assertEqual(slo_outcome(CHAT_SLO, 500.0, stalled, 3), (False, True, 310.0))
        caught_up = [100.0, *(500.0 + 10.0 * k for k in range(10))]
        self.assertEqual(
            slo_outcome(CHAT_SLO, 500.0, caught_up, 11), (False, False, 0.0)
        )
        # A late first token is a TTFT miss only, whatever follows.
        self.assertEqual(
            slo_outcome(CHAT_SLO, 500.0, [600.0, 900.0], 2), (True, False, 0.0)
        )

    def test_tpot_counts_the_tokens_a_chunk_merged(self) -> None:
        # A provider streams 11 tokens in two chunks, 400 ms apart: ten intervals
        # of 40 ms, not one of 400.
        self.assertEqual(
            slo_outcome(CHAT_SLO, 500.0, [100.0, 500.0], 11), (False, False, 0.0)
        )
        # A stream that broke off before its count keeps one token per time.
        self.assertEqual(
            slo_outcome(CHAT_SLO, 500.0, [100.0, 500.0], 0), (False, True, 350.0)
        )

    def test_the_allowance_is_capped_by_the_context_and_the_client(self) -> None:
        self.assertEqual(CHAT_SLO.output_allowance(1_000, 262_144), 4_096)
        self.assertEqual(CHAT_SLO.output_allowance(260_000, 262_144), 2_144)
        self.assertEqual(CHAT_SLO.output_allowance(1_000, 262_144, 256), 256)
        self.assertEqual(CHAT_SLO.output_allowance(262_144, 262_144), 1)

    def test_the_engine_holds_a_request_with_the_room_the_provider_gives(self) -> None:
        # An engine of 8,192 tokens beside a model of 16,384, as llama.cpp's slots
        # are: without a limit, a prompt must leave the output allowance, and with
        # one, the limit must fit.
        slots = replace(PROFILE, model_context_tokens=16_384)
        self.assertEqual(slots.model_context, 16_384)
        self.assertTrue(slots.holds(4_096, None))
        self.assertFalse(slots.holds(4_097, None))
        self.assertTrue(slots.holds(8_000, 192))
        self.assertFalse(slots.holds(8_000, 193))
        # An engine that serves the model's whole context holds every request that
        # fits it.
        self.assertEqual(PROFILE.model_context, PROFILE.context_tokens)
        self.assertTrue(PROFILE.holds(8_191, None))
        self.assertFalse(PROFILE.holds(8_192, None))


PROVIDER = Provider(
    ttft_fixed_ms=300.0,
    ttft_per_input_token_ms=0.08,
    stream_ms_per_token=20.0,
    input_usd_per_token=1e-6,
    output_usd_per_token=4e-6,
    cached_input_discount=0.75,
)


class TheProvider(unittest.TestCase):
    def test_first_token_latency_counts_every_input_token(self) -> None:
        self.assertAlmostEqual(PROVIDER.ttft_ms(10_000), 300.0 + 0.08 * 10_000)
        self.assertTrue(PROVIDER.meets_tpot(CHAT_SLO))
        slower = replace(PROVIDER, stream_ms_per_token=60.0)
        self.assertFalse(slower.meets_tpot(CHAT_SLO))

    def test_cached_input_is_priced_at_the_discount(self) -> None:
        self.assertAlmostEqual(
            PROVIDER.cost_usd(10_000, 8_000, 500),
            2_000 * 1e-6 + 8_000 * 0.25e-6 + 500 * 4e-6,
        )


class ProfileFile(unittest.TestCase):
    def test_planned_steps_add_the_margins(self) -> None:
        profile = replace(
            PROFILE, chunk_size_tokens=512, margins_ms={"prefill": 5.0, "decode": 1.0}
        )
        self.assertAlmostEqual(
            profile.prefill_ms([(1_000, 0)]),
            PROFILE.step.prefill_batch_ms([(1_000, 0)], 512) + 5.0,
        )
        self.assertEqual(profile.prefill_ms([]), 0.0)
        self.assertAlmostEqual(
            profile.decode_ms(4, 1_000), PROFILE.step.decode_step_ms(4, 1_000) + 1.0
        )

    def test_round_trip(self) -> None:
        profile = replace(
            PROFILE,
            step=replace(
                STEP,
                mixed_decode_overhead_ms=2.0,
                mixed_decode_token_work_ms=0.2,
                mixed_decode_kv_attention_work_ms=1e-5,
            ),
            provider=PROVIDER,
            model_context_tokens=131_072,
            max_running_requests=48,
            chunk_size_tokens=8_192,
            mixed_batches=True,
            margins_ms={"prefill": 5.0, "decode": 1.0, "mixed": 2.0},
            provenance={"engine": "sglang v0.5.23"},
        )
        self.assertEqual(Profile.from_json(profile.to_json()), profile)


if __name__ == "__main__":
    unittest.main()
