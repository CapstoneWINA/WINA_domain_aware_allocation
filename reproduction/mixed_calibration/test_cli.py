"""CPU regression tests for unchanged math, strict CLI and preserved v1 results."""
import contextlib
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
import hashlib
import importlib.util
from types import SimpleNamespace
from mixed_objective import COUNTS, WEIGHTS, aggregate, candidates, choose_candidate, effective
from mixed_support import CORPUS, HERE, ROOT, base_identity, identity, load, output_path, sha, verify_calculation, verify_run, write
runner_spec = importlib.util.spec_from_file_location("mixed_v2_runner_under_test", HERE / "run.py")
runner = importlib.util.module_from_spec(runner_spec)
runner_spec.loader.exec_module(runner)
parse_arguments = runner.parse_arguments
from verify_previous import verify_results, benchmark, TASKS
from verify_previous import verify_reference_sources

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
        path = ROOT / "data/calibration_sets/mixed-v1-preview/seed-42/b18000.jsonl"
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

    def test_mean_sum_exactly_match_original_implementation(self):
        source = (HERE / "reference/v1/reproduction/mixed_calibration/mixed_objective.py").read_bytes()
        baseline = {}
        exec(compile(source, "archived-mixed-objective.py", "exec"), baseline)
        rng = random.Random(42)
        for _ in range(100):
            labels = self.domains.copy()
            rng.shuffle(labels)
            errors = [rng.random() * rng.choice((1e-12, 1.0, 1e6)) for _ in labels]
            for objective in ("mean", "sum"):
                self.assertEqual(aggregate(errors, labels, objective), baseline["aggregate"](errors, labels, objective))


def fixture(base):
    campaign = base / "campaign"
    run, collection = campaign / "mean", campaign / "collection"
    rows = [json.loads(line) for line in (CORPUS / "seed-42/b18000.jsonl").read_text(encoding="utf-8").splitlines()]
    model = base / load(CORPUS / "policy.json")["tokenizer_revision"]
    write(model / "config.json", {"model_type": "qwen2", "num_hidden_layers": 28, "hidden_size": 3584})
    calibration = identity(parse_arguments(["check"]), rows, model, load(model / "config.json"))
    calibration.pop("domain")
    calibration.pop("objective")
    calibration.update(protocol="wina-mixed-calibration-v1", mixed_lock_sha256=sha(HERE / "reference/legacy-v1-lock.json"))
    for destination in (run, collection):
        records = destination / "records"
        write(records / "identity.json", base_identity())
        write(records / "calibration.json", calibration)
        for name in base_identity():
            shutil.copy2(ROOT / "reproduction" / name, records / name)
        for source, name in ((HERE / "reference/legacy-v1-lock.json", "mixed-lock.json"),
                             (CORPUS / "seed-42/b18000.jsonl", "calibration-input.jsonl"),
                             (CORPUS / "manifest.json", "input-manifest.json"), (CORPUS / "policy.json", "input-policy.json")):
            shutil.copy2(source, records / name)
    grab = {"status": "passed", "sample_count": 40, "total_tokens": 18000, "layers": {}}
    for i in range(28):
        path = output_path(collection) / f"activations/act_{i}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic unit-test fixture, not a torch tensor")
        grab["layers"][str(i)] = {"path": path.relative_to(output_path(collection)).as_posix(), "sha256": sha(path), "histograms": {}}
    write(collection / "records/grab-audit.json", grab)
    write(collection / "records/grab.json", {"status": "passed", "audit_sha256": sha(collection / "records/grab-audit.json"),
          "calibration_identity_sha256": sha(collection / "records/calibration.json")})
    audit = {"status": "passed", "objective": "mean", "domains": calibration["domains"], "lengths": calibration["lengths"],
             "sample_count": 40, "collection_audit_sha256": sha(collection / "records/grab-audit.json"), "layers": {}}
    lookups = {}
    for i in range(28):
        folder = output_path(run) / f"lookup/layer-{i}"
        folder.mkdir(parents=True)
        path = folder / "results.csv"
        path.write_text("Effective Sparsity,Activation Error,Baseline Error,"+",".join(WEIGHTS)+"\n0.66,1,2,"+",".join(["0.66"]*7)+"\n", encoding="utf-8")
        trace = folder / "candidates.jsonl"
        trace.write_text('{"synthetic_unit_test":true}\n', encoding="utf-8")
        audit["layers"][str(i)] = {"lookup": {"path": path.relative_to(output_path(run)).as_posix(), "sha256": sha(path)},
                                  "trace": {"path": trace.relative_to(output_path(run)).as_posix(), "sha256": sha(trace)}}
        lookups[f"layer-{i}/results.csv"] = sha(path)
    write(run / "records/allocate-audit.json", audit)
    write(run / "records/allocate.json", {"status": "passed", "audit_sha256": sha(run / "records/allocate-audit.json"),
          "calibration_identity_sha256": sha(run / "records/calibration.json")})
    dataset = {"sha256": {"synthetic": "fixture"}}
    for s in (0.5, 0.65):
        write(run / "records" / f"eval-{s}.json", {"status": "passed", "started_utc": "fixture"})
        write(run / "records" / f"eval-{s}-fixture.harness.json", {"results": {task: {"acc,none": 0.5} for task in TASKS}})
        write(output_path(run) / f"results/topk/{s}/lm_eval_results.json", {"model": {"sparsity": s, "greedy": True, "mask_by": "topk", "transform": True, "sparse_mode": "wina"}, "result": {task: "0.5000" for task in TASKS}})
        tag = f"s{round(s*100):03}"
        he = campaign / "humaneval/mean" / tag / ("wina-" + tag)
        write(he / "manifest.json", {"limit": 164, "sparsity": s, "allocation_sha256": lookups, "dataset_sha256": dataset["sha256"]})
        (he / "samples.jsonl").write_text("\n".join(json.dumps({"task_id": f"HumanEval/{i}", "completion": ""}) for i in range(164))+"\n", encoding="utf-8")
        write(he / "status.json", {"status": "complete", "completed": 164, "samples_sha256": sha(he / "samples.jsonl"),
              "identity": hashlib.sha256(json.dumps(load(he / "manifest.json"), sort_keys=True).encode()).hexdigest()})
    return run, rows, dataset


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

    def test_paths_cannot_target_v1_or_escape_v2(self):
        from mixed_support import run_location, RUNS
        default = run_location(parse_arguments(["check"]))
        self.assertTrue(default.is_relative_to(RUNS))
        for path in (ROOT / "runs/mixed-calibration-v1/x", RUNS, RUNS / "../escape"):
            with self.assertRaises(ValueError):
                run_location(parse_arguments(["check", "--run-dir", str(path)]))

    def test_calculation_function_and_objective_exactly_preserved(self):
        self.assertIn("process_layer_lf_sha256", verify_calculation())


class PreservationTests(unittest.TestCase):
    def test_old_results_verified_without_mutation_or_recalculation(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run, rows, dataset = fixture(base)
            before = {p: sha(p) for p in base.rglob("*") if p.is_file()}
            report = verify_results(run, "mean", rows, dataset)
            self.assertEqual(report["status"], "passed")
            self.assertFalse(report["benchmark_rerun"])
            self.assertEqual(report["conditions"]["0.65"]["benchmark"]["scores"]["mmlu"]["percent"], 50)
            self.assertEqual(before, {p: sha(p) for p in base.rglob("*") if p.is_file()})
            self.assertNotIn("torch", __import__("sys").modules)

    def test_changed_allocation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, rows, dataset = fixture(Path(temporary))
            (output_path(run) / "lookup/layer-27/results.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed artifact"):
                verify_results(run, "mean", rows, dataset)

    def test_changed_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, _, _ = fixture(Path(temporary))
            write(run / "records/eval-0.65-fixture.harness.json", {"results": {task: {"acc,none": 0.6} for task in TASKS}})
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                benchmark(run, 0.65)

    def test_wrong_objective_or_incomplete_he_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, rows, dataset = fixture(Path(temporary))
            with self.assertRaises(ValueError):
                verify_results(run, "sum", rows, dataset)
            write(run.parent / "humaneval/mean/s065/wina-s065/status.json", {"status": "running", "completed": 163})
            with self.assertRaises(ValueError):
                verify_results(run, "mean", rows, dataset)

    def test_repeated_grab_and_objective_change_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            verify_run(base, {}, "grab")
            run, _, _ = fixture(base)
            with self.assertRaises(ValueError):
                verify_run(run, {}, "grab")
            expected = load(run / "records/calibration.json")
            expected["objective"] = "sum"
            with self.assertRaisesRegex(ValueError, "Calibration/objective"):
                verify_run(run, expected, "eval")

    def test_single_directory_lifecycle_and_failed_allocate_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            old, _, _ = fixture(base)
            run = base / "v2"
            shutil.copytree(old.parent / "collection", run)
            expected = load(run / "records/calibration.json")
            expected.update(protocol="wina-mixed-calibration-v2", objective="mean", domain="mixed",
                            mixed_lock_sha256=sha(HERE / "mixed-lock.json"))
            write(run / "records/calibration.json", expected)
            verify_run(run, expected, "allocate")
            write(run / "records/allocate.json", {"status": "failed"})
            with self.assertRaisesRegex(ValueError, "already attempted"):
                verify_run(run, expected, "allocate")
            shutil.copytree(output_path(old) / "lookup", output_path(run) / "lookup")
            for name in ("allocate.json", "allocate-audit.json"):
                shutil.copy2(old / "records" / name, run / "records" / name)
            verify_run(run, expected, "eval")

    def test_archived_v1_and_v2_sources_match_original_locks(self):
        verify_reference_sources("v1", check_shared=False)
        verify_reference_sources("v2", check_shared=False)
        verify_reference_sources("unified", check_shared=False)

    def test_previous_v2_results_keep_original_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            old, rows, dataset = fixture(base)
            run = base / "previous-v2"
            shutil.copytree(old, run)
            collection = old.parent / "collection"
            shutil.copytree(output_path(collection) / "activations", output_path(run) / "activations")
            for name in ("grab.json", "grab-audit.json"):
                shutil.copy2(collection / "records" / name, run / "records" / name)
            for version in ("v2", "unified"):
                reference = HERE / f"reference/legacy-{version}-lock.json"
                calibration = load(run / "records/calibration.json")
                calibration.update(protocol="wina-mixed-calibration-v2", domain="mixed", objective="mean",
                                   mixed_lock_sha256=sha(reference))
                write(run / "records/calibration.json", calibration)
                shutil.copy2(reference, run / "records/mixed-lock.json")
                for stage in ("grab", "allocate"):
                    status = load(run / "records" / f"{stage}.json")
                    status["calibration_identity_sha256"] = sha(run / "records/calibration.json")
                    write(run / "records" / f"{stage}.json", status)
                before = {p: sha(p) for p in run.rglob("*") if p.is_file()}
                report = verify_results(run, "mean", rows, dataset)
                self.assertEqual(report["original_protocol"], "wina-mixed-calibration-v2")
                self.assertEqual(report["conditions"]["0.65"]["benchmark"]["scores"]["mmlu"]["percent"], 50)
                self.assertEqual(before, {p: sha(p) for p in run.rglob("*") if p.is_file()})
                with self.assertRaisesRegex(ValueError, "objective"):
                    verify_results(run, "sum", rows, dataset)

    def test_worst_cannot_reuse_mean_records_by_relabeling(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, _, _ = fixture(Path(temporary))
            expected = load(run / "records/calibration.json")
            expected.update(protocol="wina-mixed-calibration-v2", domain="mixed", objective="worst",
                            mixed_lock_sha256=sha(HERE / "mixed-lock.json"), domain_weight=None,
                            objective_definition="max_of_domain_mean_activation_errors")
            with self.assertRaisesRegex(ValueError, "Calibration/objective"):
                verify_run(run, expected, "allocate")


if __name__ == "__main__":
    unittest.main(verbosity=2)
