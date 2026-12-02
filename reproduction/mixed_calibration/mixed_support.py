"""Frozen mixed inputs and provenance for the domain-style v2 command line."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
from weighted_objective import NORMALIZED, WEIGHTED, objective_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / "runtime/wina"
CORPUS = ROOT / "data/calibration_sets/mixed-v1-preview"
RUNS = ROOT / "runs/mixed-calibration-v2"
for directory in ("domain_calibration", "calibration_audit", ""):
    sys.path.insert(0, str(ROOT / "reproduction" / directory))
from support import (base_identity, ensure_idle_gpu, experiment_lock, host_limits, load,
                     model_location, preserve_output, require, sha, stamp,
                     verify_hf_tokenization, write)


def verify_calculation():
    proof = load(HERE / "calculation-compatibility.json")
    require(sha(HERE / "mixed_objective.py") == proof["objective_sha256"], "Mixed objective changed")
    old_objective = (HERE / "reference/v1/reproduction/mixed_calibration/mixed_objective.py").read_bytes()
    require(hashlib.sha256(old_objective).hexdigest() == proof["legacy_objective_sha256"], "Original objective reference changed")
    # Removing only the newly added worst branch must recover the original AST.
    objective_tree = ast.parse((HERE / "mixed_objective.py").read_text(encoding="utf-8"))
    aggregate_node = next(node for node in objective_tree.body if isinstance(node, ast.FunctionDef) and node.name == "aggregate")
    first = aggregate_node.body.pop(0)
    require(isinstance(first, ast.If) and ast.dump(first.test) == ast.dump(ast.parse("objective == 'worst'", mode="eval").body), "Missing isolated worst branch")
    require(ast.dump(objective_tree) == ast.dump(ast.parse(old_objective.decode("utf-8"))), "Existing mean/sum or candidate calculation changed")
    source = (HERE / "mixed_allocate.py").read_text(encoding="utf-8")
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "process_layer")
    # Verify the historical calculation with only the new objective's isolated branches removed.
    excluded = set()
    for branch in ast.walk(node):
        if isinstance(branch, ast.If) and ast.unparse(branch.test) == "is_normalized(objective)" and not branch.orelse:
            excluded.update(range(branch.lineno, branch.end_lineno + 1))
    lines = source.splitlines()
    function = "\n".join(lines[i-1] for i in range(node.lineno, node.end_lineno+1) if i not in excluded) + "\n"
    require(hashlib.sha256(function.encode()).hexdigest() == proof["process_layer_lf_sha256"], "Greedy calculation changed")
    require(sha(HERE / "reference/legacy-v1-lock.json") == proof["legacy_lock_sha256"], "Legacy source reference changed")
    return proof


def verify_sources():
    lock = load(HERE / "mixed-lock.json")
    require(lock["protocol"] == "wina-mixed-calibration-v2", "Wrong implementation lock")
    for mode, entries in lock["files"].items():
        for relative, expected in entries.items():
            path = (ROOT / relative).resolve()
            require(path.is_relative_to(ROOT.resolve()) and path.is_file()
                    and sha(path, normalized=mode == "text_lf") == expected, f"Source/input changed: {relative}")
    verify_calculation()
    return lock


def inputs(domain="mixed", seed=42, budget=18000):
    require((domain, seed, budget) == ("mixed", 42, 18000), "Only mixed / seed 42 / 18000 tokens are prepared")
    from verify_mixed_preview import verify
    report = verify(CORPUS, check_sources=False)
    rows = [json.loads(line) for line in (CORPUS / "seed-42/b18000.jsonl").read_text(encoding="utf-8").splitlines()]
    return rows, report


def run_location(args):
    default = RUNS / args.domain / args.objective / f"b{args.budget}" / f"seed-{args.seed}"
    if args.objective in WEIGHTED:
        default /= "c-" + str(objective_spec(args.objective, args.coefficient)["coefficient"])
    path = (args.run_dir or default).resolve()
    require(path.is_relative_to(RUNS.resolve()) and path != RUNS.resolve(), "--run-dir must be a condition folder under runs/mixed-calibration-v2")
    require(not any(char in str(path) for char in (",", "=")), "Harness paths cannot contain ',' or '='")
    return path


def output_path(run):
    return run / "outputs/wina/Qwen-2.5-7B"


def identity(args, rows, model_path, config):
    record = {"protocol": "wina-mixed-calibration-v2", "domain": args.domain, "objective": args.objective,
            "input_sha256": sha(CORPUS / "seed-42/b18000.jsonl"),
            "manifest_sha256": sha(CORPUS / "manifest.json"), "policy_sha256": sha(CORPUS / "policy.json"),
            "mixed_lock_sha256": sha(HERE / "mixed-lock.json"), "baseline_identity": base_identity(),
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
