"""Separate, provenance-checked WINA calibration; GPU stages require --execute."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

from support import (CORPUS, HERE, ROOT, RUNTIME, base_identity, calibration_identity,
                     ensure_idle_gpu, experiment_lock, host_limits, load, load_inputs,
                     model_location, preserve_output, require, sha, stamp,
                     verify_addon, verify_hf_tokenization, write)


def run_location(args):
    default = ROOT / "runs/domain-calibration-v1" / args.domain / f"b{args.budget}" / f"seed-{args.seed}"
    path = (args.run_dir or default).resolve()
    require(path.is_relative_to((ROOT / "runs/domain-calibration-v1").resolve()),
            "Run directory must be inside runs/domain-calibration-v1; existing official results are separate")
    require(not any(c in str(path) for c in (",", "=")), "Harness paths cannot contain commas or '='")
    return path


def verify_run(run, identity, stage):
    records = run / "records"
    if stage == "grab":
        require(not run.exists() or not any(run.iterdir()), "Collection needs an empty run directory; existing results are never overwritten")
        return
    require(load(records / "identity.json") == base_identity(), "Original source/dependency identity changed")
    require(load(records / "calibration.json") == identity, "Calibration condition or implementation changed")
    prerequisite = "grab" if stage == "allocate" else "allocate"
    previous = load(records / f"{prerequisite}.json")
    require(previous.get("status") == "passed", f"Complete {prerequisite} first")
    require(sha(records / f"{prerequisite}-audit.json") == previous["audit_sha256"], "Stage audit changed")
    if stage == "allocate":
        require(not (records / "allocate.json").exists(), "Allocation already attempted; preserve this run and investigate the log")


def verify_artifacts(run, stage):
    records = run / "records"
    output = run / "outputs/wina/Qwen-2.5-7B"
    audit = load(records / f"{stage}-audit.json")
    require(audit["status"] == "passed" and set(audit["layers"]) == {str(i) for i in range(28)}, "Incomplete 28-layer artifact audit")
    for layer in audit["layers"].values():
        entries = [layer, *layer["histograms"].values()] if stage == "grab" else [layer["lookup"]]
        for item in entries:
            path = (output / item["path"]).resolve()
            require(path.is_relative_to(output.resolve()) and sha(path) == item["sha256"], f"Artifact missing or changed: {path}")
    return audit


def execute_stage(args, run, model_path, rows, identity, preflight_report):
    import numpy as np
    import torch
    from allocate import allocate_layers
    from collect import collect_layers

    records = run / "records"
    output = run / "outputs/wina/Qwen-2.5-7B"
    with experiment_lock(args.stage, run):
        verify_run(run, identity, args.stage)
        collection = verify_artifacts(run, "grab") if args.stage == "allocate" else None
        records.mkdir(parents=True, exist_ok=True)
        if args.stage == "grab":
            write(records / "identity.json", base_identity())
            write(records / "calibration.json", identity)
            for name in base_identity():
                shutil.copy2(ROOT / "reproduction" / name, records / name)
            shutil.copy2(CORPUS / f"{args.domain}/seed-{args.seed}/b{args.budget}.jsonl", records / "calibration-input.jsonl")
            for name in ("manifest.json", "policy.json"):
                shutil.copy2(CORPUS / name, records / f"input-{name}")
            shutil.copy2(HERE / "addon-lock.json", records / "addon-lock.json")
        started = time.monotonic()
        timestamp = stamp()
        record = {"stage":args.stage, "status":"running", "started_utc":timestamp,
                  "run_dir":str(run), "python":sys.executable, "identity":base_identity(),
                  "calibration_identity_sha256":sha(records / "calibration.json"),
                  "sample_count":len(rows), "tokens":sum(row["n_tokens"] for row in rows)}
        write(records / f"{args.stage}.json", record)
        log_path = records / f"{args.stage}-{timestamp}.log"
        with preserve_output(log_path):
            try:
                write(records / f"{args.stage}-{timestamp}.environment.json",
                      {"preflight":preflight_report, "cgroup_limits":host_limits(),
                       "note":"Host RAM and filesystem free space may describe shared host resources, not the Pod quota"})
                freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
                (records / f"{args.stage}-{timestamp}.pip-freeze.txt").write_text(freeze, encoding="utf-8")
                random.seed(1234)
                np.random.seed(1234)
                torch.manual_seed(1234)
                torch.cuda.manual_seed_all(1234)
                torch.set_num_threads(4)
                torch.cuda.reset_peak_memory_stats()
                sys.path.insert(0, str(RUNTIME))
                from utils.utils import get_sparse_model
                print(json.dumps({"stage":args.stage, "domain":args.domain, "sample_count":len(rows),
                                  "tokens":identity["budget_tokens"], "run_dir":str(run)}, indent=2), flush=True)
                with torch.no_grad():
                    model = get_sparse_model(str(model_path), device="cpu", histogram_path=str(output / "histograms"),
                                             grab_acts=args.stage == "grab", sparse_mode="wina", mask_by="threshold",
                                             torch_dtype=torch.float16, transform=True, local_files_only=True)
                model.eval()
                record["attention_implementation"] = model.config._attn_implementation
                audit_path = records / f"{args.stage}-audit.json"
                if args.stage == "grab":
                    collect_layers(model, [row["input_ids"] for row in rows], output, audit_path)
                else:
                    allocate_layers(model, output, collection, audit_path, len(rows), identity["lengths"])
                verify_addon()
                record.update(status="passed", audit_sha256=sha(audit_path),
                              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                print(f"DOMAIN {args.stage.upper()} PASSED: {len(rows)} examples, {identity['budget_tokens']} tokens", flush=True)
            except BaseException as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                raise
            finally:
                record.update(elapsed_seconds=time.monotonic()-started, log=str(log_path))
                write(records / f"{args.stage}.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "grab", "allocate", "eval"))
    parser.add_argument("--domain", choices=("general", "math", "code"), default="general")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--budget", type=int, choices=(9000, 18000, 36000), default=18000)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--sparsity", type=float, choices=(0.25, 0.4, 0.5, 0.65))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if (args.stage == "eval") != (args.sparsity is not None):
        parser.error("Only eval requires --sparsity")
    if args.stage != "check" and args.report:
        parser.error("--report is only used with check; execution records are automatic")
    os.environ.update(USE_TF="0", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    verify_addon()
    run = run_location(args)
    model_path, config = model_location()
    rows, spec, verification = load_inputs(args.domain, args.seed, args.budget, model_path / "tokenizer.json")
    verify_hf_tokenization(rows, model_path)
    identity = calibration_identity(args.domain, args.seed, args.budget, spec, model_path, config)
    if args.stage != "check":
        verify_run(run, identity, args.stage)
        if not args.execute:
            print(json.dumps({"status":"plan_only", "stage":args.stage, "run_dir":str(run),
                              "sample_count":len(rows), "total_tokens":args.budget,
                              "next":"Add --execute to run this stage"}, indent=2))
            return
        ensure_idle_gpu()
    if args.stage == "eval":
        verify_artifacts(run, "allocate")
        # The existing runner owns its own lock, full benchmark settings and saved harness output.
        subprocess.run([sys.executable, str(ROOT / "reproduction/run.py"), "eval", "--run-dir", str(run),
                        "--sparsity", str(args.sparsity), "--execute"], check=True, cwd=ROOT)
        return
    from preflight import check
    environment = check(strict=True)
    if args.stage == "check":
        report = {"status":"passed", "scope":"Adapter sources, frozen inputs, HF tokenization, model file presence and environment",
                  "domain":args.domain, "seed":args.seed, "sample_count":len(rows), "total_tokens":args.budget,
                  "run_dir":str(run), "all_30_input_files":verification["status"],
                  "model_weights_loaded":False, "full_7b_execution_validated":False,
                  "next_step":"ready_for_collection", "preflight":environment, "calibration":identity}
        if args.report:
            write(args.report.resolve(), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    execute_stage(args, run, model_path, rows, identity, environment)


if __name__ == "__main__":
    main()
