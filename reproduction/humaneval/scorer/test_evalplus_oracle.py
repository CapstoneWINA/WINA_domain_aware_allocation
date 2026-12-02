"""Run inside the scoring image; test positive, negative and mixed oracle cases."""

import unittest

from evalplus.eval import untrusted_check


class FindZeroBookkeepingTests(unittest.TestCase):
    def check_oracle(self, code, inputs, expected, status, details, entry="find_zero"):
        for fast_check in (True, False):
            with self.subTest(fast_check=fast_check):
                actual_status, actual_details = untrusted_check(
                    dataset="humaneval", code=code, inputs=inputs,
                    entry_point=entry, expected=expected, atol=1e-6,
                    ref_time=[0.001] * len(inputs), fast_check=fast_check,
                    min_time_limit=1.0, gt_time_limit_factor=4.0,
                )
                self.assertEqual(actual_status, status)
                self.assertEqual(list(actual_details), details)

    def test_correct_linear_roots_record_all_successes(self):
        self.check_oracle("def find_zero(xs): return -xs[0] / xs[1]\n",
                          [[[-1, 1]], [[2, 1]]], [1.0, -2.0], "pass", [True, True])

    def test_another_valid_root_is_accepted(self):
        # x^3-x has roots 0 and 1; the oracle must not require the reference root.
        self.check_oracle("def find_zero(xs): return 1.0\n",
                          [[[0, -1, 0, 1]]], [0.0], "pass", [True])

    def test_incorrect_root_still_fails(self):
        self.check_oracle("def find_zero(xs): return 0.0\n",
                          [[[-1, 1]]], [1.0], "fail", [False])

    def test_success_then_failure_preserves_test_order(self):
        self.check_oracle("def find_zero(xs): return 1.0\n",
                          [[[-1, 1]], [[2, 1]]], [1.0, -2.0], "fail", [True, False])

    def test_ordinary_comparison_is_unchanged(self):
        self.check_oracle("def double(x): return 2*x\n",
                          [[1], [2]], [2, 4], "pass", [True, True], entry="double")


if __name__ == "__main__":
    unittest.main(verbosity=2)
