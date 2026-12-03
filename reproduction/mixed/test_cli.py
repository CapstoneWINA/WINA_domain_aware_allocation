"""CPU regression tests for mixed objectives, run paths and stage handoff."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
import hashlib
import importlib.util
from mixed_objective import COUNTS, WEIGHTS, aggregate, candidates, choose_candidate, effective
from mixed_support import CORPUS, HERE, ROOT, identity, load, output_path, sha, verify_run, write
runner_spec = importlib.util.spec_from_file_location("mixed_runner_under_test", HERE / "run.py")
runner = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)
parse_arguments = runner.parse_arguments
from score_dev import read_lookup

class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.domains = [label for label, count in COUNTS.items() for _ in range(count)]

    def test_equal_domain_weight_changes_candidate_choice(self):
        # A: G error=0, M=C=1. B: G=1.9, M=C=0.
        # Sum selects A (26 < 26.6); macro mean selects B (1.9/3 < 2/3).
        a = [0 if label == "general" else 1 for label in self.domains]
        b = [1.9 if label == "general" else 0 for label in self.domains]
        self.assertGreater(aggregate(a, self.domains)["objective"], aggregate(b, self.domains)["objective"])
        self.assertLess(aggregate(a, self.domains, "sum")["objective"], aggregate(b, self.domains, "sum")["objective"])
        for objective, expected in (("mean", "k"), ("sum", "q")):
            def evaluate(proposal):
                values = a if proposal["q"] else b if proposal["k"] else [100]*40
                return aggregate(values, self.domains, objective)
            winner, _ = choose_candidate(dict.fromkeys(WEIGHTS, 0.0), evaluate)
            self.assertEqual(winner["projection"], expected)

    def test_interleaved_labels_and_permutation(self):
        errors = list(range(40))
        expected = aggregate(errors, self.domains)
        order = list(range(40))
        random.Random(42).shuffle(order)
        self.assertEqual(expected, aggregate([errors[i] for i in order], [self.domains[i] for i in order]))

    def test_duplicate_samples_do_not_reweight_domain(self):
        self.assertEqual(aggregate([3, 6, 9], ["general", "math", "code"])["objective"],
                         aggregate([3, 3, 6, 9], ["general", "general", "math", "code"])["objective"])

    def test_all_40_samples_influence_objective(self):
        errors = [0.0]*40
        errors[-1] = 39
        self.assertEqual(aggregate(errors, self.domains)["objective"], 1.0)

    def test_invalid_errors_and_labels_fail(self):
        for values, labels in (([1]*39, self.domains), ([float("nan")]*40, self.domains),
                               ([-1]*40, self.domains), ([1]*40, ["general"]*40),
                               ([float("inf")]*40, self.domains)):
            with self.assertRaises(ValueError):
                aggregate(values, labels)

    def test_projection_bounds_step_and_tie(self):
        current = dict.fromkeys(WEIGHTS, 0.0)
        for _, proposal in candidates(current):
            self.assertAlmostEqual(effective(proposal), 0.025/sum(WEIGHTS.values()))
        winner, _ = choose_candidate(current, lambda _: {"objective": 1})
        self.assertEqual(winner["projection"], "q")
        current["k"] = 0.875  # Upstream next step 1.05 is not a valid candidate.
        self.assertNotIn("k", [key for key, _ in candidates(current)])
        current["q"] = 0.9750000000000005
        self.assertEqual(dict(candidates(current))["q"]["q"], 1.0)
        with self.assertRaises(ValueError):
            choose_candidate(dict.fromkeys(WEIGHTS, 1.0), lambda _: {"objective": 1})

    def test_exact_frozen_input_quotas(self):
        path = CORPUS / "seed-42/b18000.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), "5b50ac634130ae1e069c261c5c73a4bd66d6f2d5756b559964f120f3751ff088")
        for domain, count in COUNTS.items():
            self.assertEqual(sum(row["domain"] == domain for row in rows), count)
            self.assertEqual(sum(len(row["input_ids"]) for row in rows if row["domain"] == domain), 6000)

    def test_worst_uses_domain_means_not_individual_maximum(self):
        errors = [14.0] + [0.0]*13 + [2.0]*13 + [0.0]*13
        result = aggregate(errors, self.domains, "worst")
        self.assertEqual(result["domain_means"], {"general": 1.0, "math": 2.0, "code": 0.0})
        self.assertEqual(result["objective"], 2.0)
        self.assertNotEqual(result["objective"], max(errors))

    def test_worst_changes_candidate_choice_from_mean(self):
        a = [3.0 if label == "code" else 0.0 for label in self.domains]
        b = [1.5]*40
        for objective, expected in (("mean", "q"), ("worst", "k")):
            def evaluate(proposal):
                values = a if proposal["q"] else b if proposal["k"] else [100.0]*40
                return aggregate(values, self.domains, objective)
            winner, trials = choose_candidate(dict.fromkeys(WEIGHTS, 0.0), evaluate)
            self.assertEqual(winner["projection"], expected)
            if objective == "worst":
                self.assertTrue(all(trial["objective"] == max(trial["domain_means"].values()) for trial in trials))

    def test_worst_is_invariant_to_permutation_and_domain_duplicates(self):
        errors = list(range(40))
        order = list(range(40))
        random.Random(42).shuffle(order)
        self.assertEqual(aggregate(errors, self.domains, "worst"),
                         aggregate([errors[i] for i in order], [self.domains[i] for i in order], "worst"))
        self.assertEqual(aggregate([3, 6, 9], ["general", "math", "code"], "worst")["objective"],
                         aggregate([3, 3, 6, 9], ["general", "general", "math", "code"], "worst")["objective"])

    def test_worst_rejects_invalid_errors_and_labels(self):
        cases = (([1]*39, self.domains), ([float("nan")]*40, self.domains),
                 ([-1]*40, self.domains), ([float("inf")]*40, self.domains), ([1]*40, ["general"]*40))
        for errors, labels in cases:
            with self.assertRaises(ValueError):
                aggregate(errors, labels, "worst")
        with self.assertRaises(ValueError):
            aggregate([1]*40, self.domains, "unknown")

    def test_mean_and_sum_regression(self):
        # Digest of the 200 serialized results produced by the original mean and sum calculations.
        digest = hashlib.sha256()
        rng = random.Random(42)
        for _ in range(100):
            labels = self.domains.copy()
            rng.shuffle(labels)
            errors = [rng.random() * rng.choice((1e-12, 1.0, 1e6)) for _ in labels]
            for objective in ("mean", "sum"):
                result = aggregate(errors, labels, objective)
                digest.update(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
        self.assertEqual(digest.hexdigest(), "9ee67712fcfd419b5c5fa1e28901fbb0e0515cdd4e6f15d439cb26dbcb714dec")


class CliTests(unittest.TestCase):
    def test_worst_cli_run_path_and_record_definition(self):
        from mixed_support import run_location
        worst = parse_arguments(["check", "--objective", "worst"])
        mean = parse_arguments(["check", "--objective", "mean"])
        self.assertIn("worst", run_location(worst).parts)
        self.assertNotEqual(run_location(worst), run_location(mean))
        rows = [json.loads(line) for line in (CORPUS / "seed-42/b18000.jsonl").read_text(encoding="utf-8").splitlines()]
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "model-revision"
            config = {"num_hidden_layers": 28, "hidden_size": 3584}
            write(model / "config.json", config)
            record = identity(worst, rows, model, config)
        self.assertEqual(record["objective"], "worst")
        self.assertIsNone(record["domain_weight"])
        self.assertEqual(record["objective_definition"], "max_of_domain_mean_activation_errors")
        for sparsity in ("0.25", "0.4", "0.5", "0.65"):
            self.assertEqual(parse_arguments(["eval", "--objective", "worst", "--sparsity", sparsity]).objective, "worst")

    def test_domain_style_flags(self):
        args = parse_arguments(["eval", "--domain", "mixed", "--seed", "42", "--budget", "18000", "--objective", "sum", "--sparsity", "0.65", "--execute"])
        self.assertEqual((args.stage, args.objective, args.seed, args.budget), ("eval", "sum", 42, 18000))
        self.assertIsNotNone(parse_arguments(["check", "--report", "check.json"]).report)

    def test_removed_and_unsupported_arguments_rejected(self):
        cases = [[stage] for stage in ("all", "smoke", "he", "export")]
        cases += [["check", *arg] for arg in (("--trial", "x"), ("--resume",), ("--inputs-only",),
                  ("--sparsities", "0.5"), ("--seed", "43"), ("--budget", "9000"), ("--domain", "general"))]
        cases += [["eval"], ["grab", "--sparsity", "0.5"], ["allocate", "--report", "x.json"]]
        for args in cases:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parse_arguments(args)
            self.assertEqual(error.exception.code, 2)

    def test_default_and_custom_run_locations(self):
        from mixed_support import RUNS, run_location
        self.assertEqual(run_location(parse_arguments(["check"])), RUNS / "mean")
        args = parse_arguments(["grab", "--objective", "mean_max", "--coefficient", ".5"])
        self.assertEqual(run_location(args), RUNS / "mean_max/c-0.5")
        custom = RUNS / "second-run"
        self.assertEqual(run_location(parse_arguments(["check", "--run-dir", str(custom)])), custom)
        for path in (ROOT / "runs/unrelated", RUNS, RUNS / "../escape"):
            with self.assertRaises(ValueError):
                run_location(parse_arguments(["check", "--run-dir", str(path)]))


class RunTests(unittest.TestCase):
    def test_grab_allocate_eval_and_dev_use_the_same_allocation(self):
        from mixed_support import inputs
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            model = Path(tmp) / "model"
            config = {"num_hidden_layers": 28, "hidden_size": 3584}
            write(model / "config.json", config)
            rows, _ = inputs()
            cal = identity(parse_arguments(["grab"]), rows, model, config)
            verify_run(run, cal, "grab")
            runner.save_identity(run, cal)
            records = run / "records"
            output = output_path(run)

            def artifact(relative, contents):
                path = output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(contents)
                return {"path": relative, "sha256": sha(path)}

            def finish(stage, audit):
                path = records / f"{stage}-audit.json"
                write(path, {"status": "passed", **audit})
                write(records / f"{stage}.json", {"status": "passed", "audit_sha256": sha(path),
                      "calibration_identity_sha256": sha(records / "calibration.json")})

            grabs = {}
            for layer in range(28):
                entry = artifact(f"activations/act_{layer}.pt", b"fixture")
                grabs[str(layer)] = {**entry, "histograms": {}}
            finish("grab", {"layers": grabs})
            verify_run(run, cal, "allocate")
            with self.assertRaises(ValueError):
                verify_run(run, cal, "grab")

            lookup = ("Effective Sparsity,Activation Error,Baseline Error," + ",".join(WEIGHTS)
                      + "\n0.66,1,2," + ",".join(["0.66"] * 7) + "\n").encode()
            layers = {}
            for layer in range(28):
                prefix = f"lookup/layer-{layer}"
                layers[str(layer)] = {"lookup": artifact(f"{prefix}/results.csv", lookup),
                                      "trace": artifact(f"{prefix}/candidates.jsonl", b"{}\n")}
            finish("allocate", {"layers": layers, "objective": "mean", "domains": cal["domains"],
                                "collection_audit_sha256": sha(records / "grab-audit.json")})
            verify_run(run, cal, "eval")
            self.assertEqual(read_lookup(run)[1:], ("mean", {str(i): layers[str(i)]["lookup"]["sha256"] for i in range(28)}))
            with self.assertRaises(ValueError):
                verify_run(run, cal, "allocate")
            with self.assertRaisesRegex(ValueError, "Calibration/objective"):
                verify_run(run, {**cal, "objective": "worst"}, "eval")
            with self.assertRaisesRegex(ValueError, "Calibration/objective"):
                verify_run(run, {**cal, "coefficient": .5}, "eval")
            (output / "lookup/layer-27/results.csv").write_bytes(b"changed")
            for check in (lambda: verify_run(run, cal, "eval"), lambda: read_lookup(run)):
                with self.assertRaisesRegex(ValueError, "changed artifact"):
                    check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
