"""Read-only verification of completed prior results; never reruns a benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from mixed_support import (CORPUS, HERE, ROOT, base_identity, checked_file, inputs, load,
                           output_path, require, sha, stamp, verify_sources, write)
from allocate import validate_lookup

TASKS = ("piqa", "arc_challenge", "winogrande", "hellaswag", "mmlu", "gsm8k")


def verify_reference_sources(version, check_shared=True):
    reference = HERE / f"reference/legacy-{version}-lock.json"
    require(version in ("v1", "v2", "unified", "worst", "coeff", "normalized"), "Unknown archived release")
    prefix = "reproduction/mixed_calibration_v2/" if version == "v2" else "reproduction/mixed_calibration/"
    archive = HERE / "reference" / version
    # Keep the historical calculation sources, not entire obsolete deployment kits.
    calculation_files = {"mixed_objective.py", "mixed_allocate.py", "weighted_objective.py"}
    for mode, entries in load(reference)["files"].items():
        for relative, expected in entries.items():
            if relative.startswith(prefix) and Path(relative).name in calculation_files:
                data = (archive / relative).read_bytes()
                if mode == "text_lf":
                    data = data.decode("utf-8").replace("\r\n", "\n").encode("utf-8")
                require(hashlib.sha256(data).hexdigest() == expected, f"Archived {version} source changed: {relative}")
            elif check_shared and Path(relative).suffix.lower() != ".md" and (relative.startswith(("data/", "cache/", "runtime/"))
                                   or relative in {"reproduction/source-lock.json", "reproduction/assets-lock.json", "reproduction/requirements.txt"}):
                path = (ROOT / relative).resolve()
                require(path.is_relative_to(ROOT.resolve()) and path.is_file()
                        and sha(path, normalized=mode == "text_lf") == expected, f"Prior source/input changed: {relative}")


def verify_v1_sources():
    verify_reference_sources("v1")


def stage_audit(run, stage, baseline, calibration, reference=None):
    reference = reference or HERE / "reference/legacy-v1-lock.json"
    records = run / "records"
    require(load(records / "identity.json") == baseline, "Legacy base identity changed")
    require(load(records / "calibration.json") == calibration, "Legacy calibration differs")
    require(sha(records / "mixed-lock.json") == sha(reference)
            == calibration["mixed_lock_sha256"], "Legacy implementation record changed")
    require(sha(records / "calibration-input.jsonl") == calibration["input_sha256"], "Archived input changed")
    require(sha(records / "input-manifest.json") == calibration["manifest_sha256"], "Archived input manifest changed")
    require(sha(records / "input-policy.json") == calibration["policy_sha256"], "Archived input policy changed")
    for name, expected in baseline.items():
        require(sha(records / name) == expected, f"Archived base identity changed: {name}")
    status = load(records / f"{stage}.json")
    path = records / f"{stage}-audit.json"
    require(status["status"] == "passed" and sha(path) == status["audit_sha256"], f"Legacy {stage} incomplete/changed")
    require(status["calibration_identity_sha256"] == sha(records / "calibration.json"), "Legacy stage identity changed")
    audit = load(path)
    require(audit["status"] == "passed" and set(audit["layers"]) == {str(i) for i in range(28)}, "Incomplete legacy layer audit")
    for layer in audit["layers"].values():
        entries = [layer, *layer["histograms"].values()] if stage == "grab" else [layer["lookup"], layer["trace"]]
        for entry in entries:
            checked_file(output_path(run), entry)
    return audit


def benchmark(run, sparsity):
    status_path = run / "records" / f"eval-{sparsity}.json"
    record = load(status_path)
    require(record["status"] == "passed", f"Benchmark {sparsity} is not complete")
    result_path = output_path(run) / f"results/topk/{sparsity}/lm_eval_results.json"
    result = load(result_path)
    expected = {"sparsity": sparsity, "greedy": True, "mask_by": "topk", "transform": True, "sparse_mode": "wina"}
    require(all(result["model"][key] == value for key, value in expected.items()), "Wrong benchmark condition")
    harness = run / "records" / f"eval-{sparsity}-{record['started_utc']}.harness.json"
    full = load(harness)
    scores = {}
    for task in TASKS:
        metrics = full["results"][task]
        metric = next((key for key in ("acc_norm,none", "exact_match,flexible-extract", "acc,none") if key in metrics), None)
        require(metric is not None, f"Missing benchmark metric: {task}")
        value = float(metrics[metric])
        require(math.isfinite(value) and 0 <= value <= 1 and abs(float(result["result"][task])-value) <= 0.000051,
                f"Invalid/inconsistent benchmark score: {task}")
        scores[task] = {"metric": metric, "value": value, "percent": value*100}
    files = {path.relative_to(run).as_posix(): sha(path) for path in (status_path, result_path, harness)}
    seal = run / "records" / f"eval-{sparsity}-mixed-integrity.json"
    if seal.exists():
        require(load(seal)["files"] == files, "Sealed benchmark files changed")
    return {"status": "passed", "scores": scores, "files": files,
            "reported_actual_sparsity": result["result"].get("actual_sparsity")}


def humaneval(campaign, objective, sparsity, lookups, dataset, folder_override=None):
    require(dataset is not None, "Existing HE dataset manifest is required to verify HE generation")
    tag = f"s{round(sparsity*100):03}"
    folder = folder_override or campaign / "humaneval" / objective / tag / ("wina-" + tag)
    status, manifest = load(folder / "status.json"), load(folder / "manifest.json")
    require(status["status"] == "complete" and status["completed"] == manifest["limit"] == 164, "Legacy HE generation is incomplete")
    require(manifest["sparsity"] == sparsity and manifest["allocation_sha256"] == lookups, "Legacy HE allocation differs")
    require(manifest["dataset_sha256"] == dataset["sha256"], "Legacy HE dataset differs")
    require(status["identity"] == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(), "Legacy HE generation identity changed")
    path = folder / "samples.jsonl"
    require(sha(path) == status["samples_sha256"], "Legacy HE samples changed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == 164 and {row["task_id"] for row in rows} == {f"HumanEval/{i}" for i in range(164)}
            and all(isinstance(row["completion"], str) for row in rows), "Legacy HE tasks missing or duplicated")
    return {"generation": "complete", "tasks": 164, "samples_sha256": sha(path),
            "HE_HEplus_scoring": "not checked; separate scorer results are not generation results"}


def verify_results(run, objective, rows, dataset):
    campaign = run.parent
    baseline = base_identity()
    calibration = load(run / "records/calibration.json")
    protocol = calibration["protocol"]
    require(protocol in ("wina-mixed-calibration-v1", "wina-mixed-calibration-v2"), "Unknown prior run protocol")
    old_layout = protocol == "wina-mixed-calibration-v1"
    collection = campaign / "collection" if old_layout else run
    if old_layout:
        reference = HERE / "reference/legacy-v1-lock.json"
    else:
        require(calibration["domain"] == "mixed" and calibration["objective"] == objective, "Prior objective differs")
        reference = next((path for path in (HERE / "reference/legacy-v2-lock.json", HERE / "reference/legacy-unified-lock.json", HERE / "reference/legacy-worst-lock.json", HERE / "reference/legacy-coeff-lock.json", HERE / "reference/legacy-normalized-lock.json", HERE / "mixed-lock.json")
                          if sha(path) == calibration["mixed_lock_sha256"]), None)
        require(reference is not None, "Unrecognized prior v2 implementation")
    expected = {"protocol": protocol, "baseline_identity": baseline,
                "input_sha256": sha(CORPUS / "seed-42/b18000.jsonl"),
                "manifest_sha256": sha(CORPUS / "manifest.json"), "policy_sha256": sha(CORPUS / "policy.json"),
                "sample_ids": [row["sample_id"] for row in rows], "domains": [row["domain"] for row in rows],
                "lengths": [row["n_tokens"] for row in rows], "sample_count": 40, "tokens": 18000,
                "data_seed": 42, "execution_seed": 1234, "cpu_threads": 4, "dtype": "float16",
                "transform": True, "calibration_mask_by": "threshold", "eval_mask_by": "topk",
                "last_fraction": 0.25, "target_sparsity": 0.66, "base_step_size": 0.025,
                "model_revision": load(CORPUS / "policy.json")["tokenizer_revision"], "num_layers": 28, "hidden_size": 3584,
                "aggregation": "Python math.fsum (FP64) over unchanged upstream per-sample errors",
                "domain_weight": {domain: 1/3 for domain in ("general", "math", "code")}}
    require(all(calibration[key] == value for key, value in expected.items()), "Legacy input/calculation profile differs")
    grab = stage_audit(collection, "grab", baseline, calibration, reference)
    audit = stage_audit(run, "allocate", baseline, calibration, reference)
    require(grab["sample_count"] == 40 and grab["total_tokens"] == 18000, "Legacy collection size differs")
    require(audit["objective"] == objective and audit["domains"] == calibration["domains"]
            and audit["lengths"] == calibration["lengths"] and audit["sample_count"] == 40, "Legacy allocation objective/input differs")
    require(audit["collection_audit_sha256"] == sha(collection / "records/grab-audit.json"), "Legacy collection link differs")
    lookups = {}
    for index in range(28):
        path = output_path(run) / f"lookup/layer-{index}/results.csv"
        validate_lookup(path)
        lookups[f"layer-{index}/results.csv"] = sha(path)
    conditions = {}
    for s in (0.5, 0.65):
        tag = f"s{round(s*100):03}"
        he_folder = ROOT / "runs/mixed-heplus-v2" / objective / "seed-42" / tag / ("wina-" + tag)
        he = humaneval(campaign, objective, s, lookups, dataset) if old_layout else (
            humaneval(campaign, objective, s, lookups, dataset, he_folder) if (he_folder / "status.json").exists()
            else {"generation": "not found at the documented separate HE path", "HE_HEplus_scoring": "not checked"})
        conditions[str(s)] = {"benchmark": benchmark(run, s), "humaneval": he}
    return {"status": "passed", "legacy_run": str(run), "objective": objective, "conditions": conditions,
            "read_only": True, "benchmark_rerun": False, "original_records_rewritten": False,
            "original_protocol": protocol,
            "note": "Original execution records retain their original implementation identity; no relabeling or copying."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objective", choices=("mean", "sum"), default="mean")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    verify_sources()
    run = (args.run_dir or ROOT / "runs/mixed-calibration-v1/seed-42/b18000/preview-001" / args.objective).resolve()
    require(any(run.is_relative_to((ROOT / "runs" / name).resolve()) for name in ("mixed-calibration-v1", "mixed-calibration-v2")), "Expected a mixed experiment run directory")
    saved = load(run / "records/calibration.json")
    if saved["protocol"] == "wina-mixed-calibration-v1":
        require(run.name == args.objective, "Expected v1 objective directory")
        verify_reference_sources("v1")
    elif saved["mixed_lock_sha256"] == sha(HERE / "reference/legacy-v2-lock.json"):
        verify_reference_sources("v2")
    elif saved["mixed_lock_sha256"] == sha(HERE / "reference/legacy-unified-lock.json"):
        verify_reference_sources("unified")
    elif saved["mixed_lock_sha256"] == sha(HERE / "reference/legacy-worst-lock.json"):
        verify_reference_sources("worst")
    elif saved["mixed_lock_sha256"] == sha(HERE / "reference/legacy-coeff-lock.json"):
        verify_reference_sources("coeff")
    require(not (RUNTIME_LOCK := ROOT / "runtime/wina/.reproduction-active.lock").exists(), f"Finish the active experiment first: {RUNTIME_LOCK}")
    rows, _ = inputs()
    dataset_path = ROOT / "cache/humanevalplus-v0.1.10/manifest.json"
    dataset = load(dataset_path) if dataset_path.is_file() else None
    result = verify_results(run, args.objective, rows, dataset)
    report = (args.report or ROOT / "reproduction/checks" / f"mixed-preservation-{args.objective}-{stamp()}.json").resolve()
    require(report.is_relative_to((ROOT / "reproduction/checks").resolve()), "Reports must be under reproduction/checks; old runs are read-only")
    require(not report.exists(), "Choose a new report path")
    write(report, result)
    for sparsity, condition in result["conditions"].items():
        print(f"EXISTING {sparsity}: " + ", ".join(f"{task}={metric['percent']:.4f}%" for task, metric in condition["benchmark"]["scores"].items()))
    print(f"LEGACY_RESULTS_VERIFIED {report}")
    print("No grab, allocation, generation, scoring or benchmark was executed.")


if __name__ == "__main__":
    main()
