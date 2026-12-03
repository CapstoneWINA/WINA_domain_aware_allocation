"""Inputs, output paths and stage validation for mixed-domain calibration."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from mixed_objective import COUNTS
from weighted_objective import NORMALIZED, WEIGHTED, objective_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / "runtime/wina"
CORPUS = ROOT / "data/calibration_sets/mixed"
RUNS = ROOT / "runs/mixed"
for directory in ("domain_calibration", "calibration_audit", ""):
    sys.path.insert(0, str(ROOT / "reproduction" / directory))
from support import (base_identity, ensure_idle_gpu, experiment_lock, host_limits, load,
                     model_location, preserve_output, require, sha, stamp,
                     verify_hf_tokenization, write)


def inputs(domain="mixed", seed=42, budget=18000):
    require((domain, seed, budget) == ("mixed", 42, 18000), "Expected the published mixed input: seed 42, 18000 tokens")
    manifest = load(CORPUS / "manifest.json")
    relative = "seed-42/b18000.jsonl"
    path = CORPUS / relative
    require(sha(path) == manifest["files"][relative]["sha256"], "Mixed calibration input changed")
    require(sha(CORPUS / "policy.json") == manifest["policy_sha256"], "Mixed input policy changed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    counts = Counter(row["domain"] for row in rows)
    require(counts == COUNTS, "Expected 14 general, 13 math and 13 code QA")
    tokens = Counter()
    for row in rows:
        tokens[row["domain"]] += len(row["input_ids"])
    require(all(tokens[d] == 6000 for d in COUNTS), "Expected 6000 input tokens per domain")
    return rows, {"examples": len(rows), "total_tokens": sum(tokens.values()), "domain_tokens": dict(tokens)}


def run_location(args):
    default = RUNS / args.objective
    if args.objective in WEIGHTED:
        default /= "c-" + str(objective_spec(args.objective, args.coefficient)["coefficient"])
    path = (args.run_dir or default).resolve()
    require(path.is_relative_to(RUNS.resolve()) and path != RUNS.resolve(), "--run-dir must be a condition folder under runs/mixed")
    require(not any(char in str(path) for char in (",", "=")), "Harness paths cannot contain ',' or '='")
    return path


def output_path(run):
    return run / "outputs/wina/Qwen-2.5-7B"


def identity(args, rows, model_path, config):
    record = {"protocol": "mixed", "domain": args.domain, "objective": args.objective,
            "input_sha256": sha(CORPUS / "seed-42/b18000.jsonl"),
            "manifest_sha256": sha(CORPUS / "manifest.json"), "policy_sha256": sha(CORPUS / "policy.json"),
            "baseline_identity": base_identity(),
            "model_revision": model_path.name, "model_config_sha256": sha(model_path / "config.json"),
            "num_layers": config["num_hidden_layers"], "hidden_size": config["hidden_size"],
            "sample_ids": [row["sample_id"] for row in rows], "domains": [row["domain"] for row in rows],
            "lengths": [row["n_tokens"] for row in rows], "sample_count": len(rows), "tokens": args.budget,
            "data_seed": args.seed, "execution_seed": 1234, "cpu_threads": 4, "dtype": "float16",
            "transform": True, "calibration_mask_by": "threshold", "eval_mask_by": "topk",
            "last_fraction": 0.25, "target_sparsity": 0.66, "base_step_size": 0.025,
            "aggregation": "Python math.fsum (FP64) over unchanged upstream per-sample errors",
            "domain_weight": {domain: 1/3 for domain in ("general", "math", "code")}}
    if args.objective == "worst":
        # Max is symmetric across domains, but has no fixed 1/3 averaging weights.
        record["domain_weight"] = None
        record["objective_definition"] = "max_of_domain_mean_activation_errors"
    elif args.objective in WEIGHTED:
        record["coefficient"] = objective_spec(args.objective, args.coefficient)["coefficient"]
        record["objective_definition"] = {
            "mean_max": "domain_mean + coefficient * domain_max",
            "mean_std": "domain_mean + coefficient * population_std_of_domain_means",
            NORMALIZED: "domain_mean + coefficient * mean(candidate_domain_scales) * max(domain_mean_error / candidate_domain_scale)",
        }[args.objective]
    return record


def checked_file(base, entry):
    path = (base / entry["path"]).resolve()
    require(path.is_relative_to(base.resolve()) and path.is_file() and sha(path) == entry["sha256"],
            f"Missing or changed artifact: {path}")
    return path


def verify_stage(run, stage, expected):
    records = run / "records"
    require(load(records / "identity.json") == base_identity(), "Base source/dependency identity changed")
    require(load(records / "calibration.json") == expected, "Calibration/objective changed; use a new --run-dir")
    status = load(records / f"{stage}.json")
    audit_path = records / f"{stage}-audit.json"
    require(status.get("status") == "passed" and sha(audit_path) == status["audit_sha256"], f"{stage} incomplete or audit changed")
    require(status["calibration_identity_sha256"] == sha(records / "calibration.json"),
            f"{stage} was produced with a different calibration")
    audit = load(audit_path)
    require(audit["status"] == "passed" and set(audit["layers"]) == {str(i) for i in range(28)}, "Incomplete 28-layer audit")
    for item in audit["layers"].values():
        entries = [item, *item["histograms"].values()] if stage == "grab" else [item["lookup"], item["trace"]]
        for entry in entries:
            checked_file(output_path(run), entry)
    return audit


def verify_allocation(run, objective, expected):
    audit = verify_stage(run, "allocate", expected)
    require(audit["objective"] == objective_spec(objective, expected.get("coefficient")), "Wrong allocation objective/coefficient")
    records = run / "records"
    grab = load(records / "grab.json")
    require(grab["status"] == "passed" and sha(records / "grab-audit.json") == grab["audit_sha256"]
            == audit["collection_audit_sha256"], "Collection audit changed")
    return audit


def verify_run(run, expected, stage):
    if stage == "grab":
        require(not run.exists() or not any(run.iterdir()), "Grab requires an empty --run-dir")
    elif stage == "allocate":
        verify_stage(run, "grab", expected)
        require(not (run / "records/allocate.json").exists(), "Allocation already attempted; use a new --run-dir")
        require(not (run / "records/allocate-audit.json").exists() and not (output_path(run) / "lookup").exists(),
                "Existing allocation output is preserved; no resume or overwrite")
    elif stage == "eval":
        verify_allocation(run, expected["objective"], expected)
    else:
        raise ValueError(f"Unexpected stage: {stage}")
