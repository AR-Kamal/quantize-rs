"""How speed_check.py decides, with made-up latencies."""
import unittest

from speed_check import compare, ratio


class SpeedCheckTests(unittest.TestCase):
    def check(self, new):
        """FP32 takes 20 ms and the baseline 10 ms. `new` holds the latencies of the new version."""
        new, order = iter(new), []

        def measure(variant):
            order.append(variant)
            return next(new) if variant == "new" else {"fp32": 20.0, "baseline": 10.0}[variant]

        times, too_slow = compare(["fp32", "baseline", "new"], measure, rounds=3, limit=10)
        return times, too_slow, order

    def test_variants_take_turns(self):
        times, too_slow, order = self.check([8, 8, 8])
        self.assertFalse(too_slow)
        self.assertEqual(ratio(times, "fp32", "new"), 2.5)
        self.assertEqual(order[:6], ["fp32", "baseline", "new", "new", "baseline", "fp32"])

    def test_noise_is_measured_again(self):
        times, too_slow, _ = self.check([12, 12, 10] + [10] * 6)
        self.assertFalse(too_slow)
        self.assertEqual(len(times["new"]), 9)

    def test_a_slowdown_that_noise_hides_at_first_fails(self):
        self.assertTrue(self.check([10.6, 10.6, 10] + [12] * 6)[1])

    def test_a_small_slowdown_passes(self):
        times, too_slow, _ = self.check([10.4] * 3)
        self.assertFalse(too_slow)
        self.assertEqual(len(times["new"]), 3)
        self.assertFalse(self.check([11] * 9)[1])

    def test_without_a_baseline_nothing_fails(self):
        self.assertFalse(compare(["fp32", "new"], {"fp32": 10.0, "new": 99.0}.get, rounds=3, limit=10)[1])


if __name__ == "__main__":
    unittest.main()
