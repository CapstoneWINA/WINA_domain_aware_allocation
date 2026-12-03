"""Regression checks for coefficient formulas, routing, identities and held-out decisions."""
import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest

from test_cli import parse_arguments
from mixed_support import identity, run_location, write
from mixed_allocate import aggregate
from mixed_objective import choose_candidate, WEIGHTS
from weighted_objective import objective_spec
from score_dev import SPARSITIES, compare, dev_inputs, summarize


class CoefficientTests(unittest.TestCase):
    def test_exact_two_objectives_and_zero(self):
        labels = ["general"]*14 + ["math"]*13 + ["code"]*13
        errors = [1]*14 + [1]*13 + [7]*13
        for name, term in (("mean_max", 7), ("mean_std", math.sqrt(8))):
            self.assertEqual(aggregate(errors, labels, objective_spec(name, 0))["objective"], 3)
            row = aggregate(errors, labels, objective_spec(name, .25))
            self.assertEqual(row["objective"], 3 + .25*term)
            self.assertEqual(row["std"], math.sqrt(8))
            self.assertEqual(row["counts"], {"general": 14, "math": 13, "code": 13})

    def test_weight_can_change_actual_candidate_selection(self):
        labels = ["general", "math", "code"]
        for name in ("mean_max", "mean_std"):
            for weight, expected in ((.25, "q"), (.5, "k")):
                def evaluate(proposal):
                    losses = [1, 1, 7] if proposal["q"] else [4]*3 if proposal["k"] else [99]*3
                    return aggregate(losses, labels, objective_spec(name, weight))
                winner, _ = choose_candidate(dict.fromkeys(WEIGHTS, 0), evaluate)
                self.assertEqual(winner["projection"], expected)

    def test_invalid_cli_and_distinct_run_identities(self):
        for extra in (["--objective", "mean_max"], ["--coefficient", ".25"],
                      ["--objective", "worst", "--coefficient", ".25"],
                      *[["--objective", "mean_std", "--coefficient", v] for v in ("nan", "inf", "-1")]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_arguments(["allocate", *extra])
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/"model"
            config = {"num_hidden_layers": 28, "hidden_size": 3584}
            write(model/"config.json", config)
            paths = set()
            for name in ("mean_max", "mean_std"):
                for c in (.125, .25, .5):
                    args = parse_arguments(["grab", "--objective", name, "--coefficient", str(c)])
                    paths.add(run_location(args))
                    self.assertEqual(identity(args, [], model, config)["coefficient"], c)
            self.assertEqual(len(paths), 6)

    def test_dev_inputs_and_paired_guard(self):
        rows, hashes = dev_inputs()
        self.assertEqual(len(rows), 60)
        self.assertEqual(len(hashes), 3)
        before = summarize(rows, [1]*20 + [4]*20 + [4]*20)
        after = summarize(rows, [2]*20 + [3.5]*20 + [3.5]*20)
        base = {"status": "passed", "profile": {"metric":"test"}, "objective":"mean",
                "results": {str(s):before for s in SPARSITIES}}
        alternate = {**base, "objective": objective_spec("mean_std", .25), "results": {str(s):dict(after) for s in SPARSITIES}}
        with contextlib.redirect_stdout(io.StringIO()):
            guard, change = compare(base, alternate, 1)
            self.assertTrue(guard)
            self.assertEqual(change, -12.5)
            alternate["results"]["0.65"]["mean"] = 3.1
            self.assertFalse(compare(base, alternate, 1)[0])
            with self.assertRaises(ValueError):
                compare(base, {**alternate, "profile": {}}, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
