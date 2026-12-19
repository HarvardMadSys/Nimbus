"""Local observations and boundaries on the event loop's clock."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import Mock

from llm_nimbus.driver import Nimbus
from tests.fixtures import PROFILE


class Driver(unittest.TestCase):
    def setUp(self) -> None:
        self.loop = Mock()
        self.loop.time.return_value = 0.0
        self.settled = []
        self.driver = Nimbus(
            replace(PROFILE, max_running_requests=1),
            "fcfs_cutoff",
            loop=self.loop,
            step_window_ms=10.0,
            on_settled=self.settled.extend,
        )
        self.addCleanup(self.driver.close)
        self.driver.arrive("a", 100)

    def test_an_early_cancel_counts_the_first_chunk_once(self) -> None:
        driver = self.driver
        self.loop.time.return_value = 0.1
        driver.tokens("a", 2, observed_ms=100.0)
        self.assertEqual(driver.wake_ms, 110.0)
        self.loop.time.return_value = 0.101
        driver.cancel("a")
        summary = driver.settle("a", ended="cancelled")
        self.assertEqual((summary.first_token_ms, summary.output_tokens), (100.0, 2))
        self.assertFalse(summary.ttft_miss or summary.tpot_miss)
        self.loop.time.return_value = 0.11
        driver.flush()
        self.assertEqual(self.settled, [])
        self.assertFalse(driver.requests)

    def test_flush_leaves_the_waiters_future_cutoff_armed(self) -> None:
        driver = self.driver
        driver.arrive("b", 100)
        self.loop.time.return_value = 0.1
        driver.tokens("a", 1, observed_ms=95.0)
        self.loop.time.return_value = 0.101
        driver.flush()
        driver.flush()
        self.assertEqual(driver.snapshot().now_ms, 101.0)
        self.assertEqual(driver.requests["a"].first_token_ms, 95.0)
        self.assertEqual(driver.requests["b"].status, "waiting")
        self.assertEqual(driver.wake_ms, 170.0)
        self.loop.time.return_value = 0.16
        driver.tokens("a", 1, observed_ms=150.0)
        driver.complete("a", 2, observed_ms=151.0)
        driver.flush()
        self.assertEqual(self.settled, ["a"])
        summary = driver.settle("a")
        self.assertEqual(summary.completion_ms, 151.0)
        self.assertTrue(summary.tpot_miss)
        self.assertEqual(summary.tpot_overrun_ms, 5.0)

    def test_a_late_first_report_delivers_overdue_cutoffs_first(self) -> None:
        expected = {
            "fcfs_cutoff": ("remote", "remote_at_cutoff"),
            "greedy": ("remote", "remote_at_cutoff"),
            "certified_commit": ("local", "committed"),
        }
        for policy, (want_route, want_decision) in expected.items():
            with self.subTest(policy=policy):
                loop = Mock()
                loop.time.return_value = 0.0
                routed: list[tuple[str, str]] = []
                driver = Nimbus(
                    PROFILE,
                    policy,
                    loop=loop,
                    step_window_ms=10.0,
                    on_dispatch=lambda req, route, out=routed: out.append((req, route)),
                )
                self.addCleanup(driver.close)
                driver.arrive("a", 100)
                driver.arrive("b", 100)
                cutoff_ms = driver.requests["b"].cutoff_ms
                self.assertEqual(driver.wake_ms, cutoff_ms)
                loop.time.return_value = (cutoff_ms + 1.0) / 1_000.0
                driver.tokens("a", 1, observed_ms=cutoff_ms - 14.0)
                self.assertEqual(driver.requests["b"].route, want_route)
                self.assertEqual(driver.decision("b"), want_decision)
                self.assertEqual(routed[1], ("b", want_route))
