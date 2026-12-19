"""Latency readings from telemetry records: TTFT from arrival to the first token,
TPOT a response's mean interval after it, and their percentiles over every
record."""

from __future__ import annotations

import unittest

from llm_nimbus.server.telemetry import latency_readings, tpot_ms, ttft_s


class LatencyReadingsTest(unittest.TestCase):
    def test_ttft_runs_to_the_first_token_and_tpot_averages_the_rest(self):
        record = {
            "arrival_ms": 1_000.0,
            "first_token_ms": 1_400.0,
            "token_ms": [1_400.0, 1_480.0, 1_620.0],
        }
        self.assertAlmostEqual(ttft_s(record), 0.4)
        # The mean interval after the first token, however uneven the gaps.
        self.assertAlmostEqual(tpot_ms(record), 110.0)
        self.assertIsNone(tpot_ms({**record, "token_ms": [1_400.0]}))
        # A provider that merges tokens into chunks reports how many it streamed.
        self.assertAlmostEqual(tpot_ms({**record, "output_tokens": 5}), 55.0)
        never = {"arrival_ms": 1_000.0, "first_token_ms": None, "token_ms": []}
        self.assertIsNone(ttft_s(never))
        self.assertIsNone(tpot_ms(never))

    def test_readings_pool_every_record_and_interpolate_between_ranks(self):
        # TTFTs of 1 to 4 s and TPOTs of 10 to 40 ms; a request that never had a
        # first token adds to neither.
        records = [
            {
                "arrival_ms": 0.0,
                "first_token_ms": 1_000.0 * k,
                "token_ms": [1_000.0 * k, 1_000.0 * k + 10.0 * k],
            }
            for k in (1, 2, 3, 4)
        ]
        records.append({"arrival_ms": 0.0, "first_token_ms": None, "token_ms": []})
        readings = latency_readings(records)
        self.assertAlmostEqual(readings.ttft_p50_s, 2.5)
        self.assertAlmostEqual(readings.ttft_p90_s, 3.7)
        self.assertAlmostEqual(readings.tpot_p99_ms, 39.7)
        self.assertEqual(
            str(readings),
            "TTFT P50 / P90 / P99 2.50 / 3.70 / 3.97 s; "
            "TPOT P50 / P90 / P99 25 / 37 / 40 ms",
        )
        self.assertEqual(
            str(latency_readings([])),
            "TTFT P50 / P90 / P99 - s; TPOT P50 / P90 / P99 - ms",
        )


if __name__ == "__main__":
    unittest.main()
