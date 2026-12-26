import unittest

from analyze import pairs, summarize


def turn(i, previous, route="local", **kwargs):
    row = {
        "i": i,
        "session": i % 2,
        "predecessor": previous,
        "at_ms": i * 100,
        "think_ms": 0,
        "prompt": 100,
        "reused": 0,
        "output": 10,
        "out": 10,
        "route": route,
        "ok": True,
        "ttft_ms": 60000,
        "tpot_ms": 50,
        "mirror": 20,
        "cached": 30,
    }
    row.update(kwargs)
    return row


class Analysis(unittest.TestCase):
    def test_chains_follow_the_predecessor(self):
        s = summarize(
            [
                turn(0, -1, "cloud"),
                turn(1, -1, "cloud"),
                turn(2, 0, "cloud"),
                turn(3, 1),
                turn(5, 3, "cloud"),
            ]
        )
        self.assertEqual((s["starts"], s["continuations"], s["longest"]), (3, 1, 2))
        self.assertAlmostEqual(float(s["mock_usd"]), 0.000078)

    def test_miss_union_and_strict_deadlines(self):
        s = summarize(
            [turn(0, -1), turn(1, -1, ok=False), turn(2, 0, ttft_ms=60001, tpot_ms=51)]
        )
        self.assertEqual(
            (s["miss_or_error"], s["errors"], s["ttft_misses"], s["tpot_misses"]),
            (2, 1, 1, 1),
        )
        self.assertEqual(s["ttft_p50_ms"], 60000.5)

    def test_partial_overlap_and_cache_error(self):
        a = [turn(0, -1), turn(1, -1, "cloud")]
        b = [turn(0, -1, mirror=30), turn(1, -1, tiers={"host": 25}), turn(2, 0)]
        p = pairs(a, b)
        self.assertEqual(
            (p["overlap"], p["paired_local"], p["with_host_hit"]), (2, 1, 1)
        )
        self.assertEqual(p["paired_absolute_error_tokens"], [10, 0])
        b[1]["prompt"] += 1
        with self.assertRaises(ValueError):
            pairs(a, b)


if __name__ == "__main__":
    unittest.main()
