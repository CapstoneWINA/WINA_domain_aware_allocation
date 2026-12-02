"""Domain-style mixed calibration: check / grab / allocate / eval only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from weighted_objective import WEIGHTED, objective_spec

sys.dont_write_bytecode = True
from mixed_support import (CORPUS, HERE, ROOT, RUNS, RUNTIME, base_identity, ensure_idle_gpu,
                           experiment_lock, host_limits, identity, inputs, load, model_location,
                           output_path, preserve_output, require, run_location, sha, stamp,
                           verify_hf_tokenization, verify_run, verify_sources, verify_stage, write)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "grab", "allocate", "eval"))
    parser.add_argument("--domain", choices=("mixed",), default="mixed")
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--budget", type=int, choices=(18000,), default=18000)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--objective", choices=("mean", "sum", "worst", *WEIGHTED), default="mean")
    parser.add_argument("--coefficient", type=float, help="lambda for mean_max/mean_max_normalized, beta for mean_std")
    parser.add_argument("--reuse-grab-from", type=Path, help="grab: import a verified mixed-v2 collection")
    parser.add_argument("--sparsity", type=float, choices=(0.25, 0.4, 0.5, 0.65))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        objective_spec(args.objective, args.coefficient)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.stage == "eval") != (args.sparsity is not None):
        parser.error("Only eval requires --sparsity")
    if args.stage != "check" and args.report:
        parser.error("--report is only used with check")
    if args.reuse_grab_from and args.stage != "grab":
        parser.error("--reuse-grab-from applies only to grab")
    return args


def save_identity(run, calibration):
    records = run / "records"
    records.mkdir(parents=True, exist_ok=True)
    write(records / "identity.json", base_identity())
    write(records / "calibration.json", calibration)
    for name in base_identity():
        shutil.copy2(ROOT / "reproduction" / name, records / name)
    for source, name in ((CORPUS / "seed-42/b18000.jsonl", "calibration-input.jsonl"),
                         (CORPUS / "manifest.json", "input-manifest.json"),
                         (CORPUS / "policy.json", "input-policy.json"),
                         (HERE / "mixed-lock.json", "mixed-lock.json")):
        shutil.copy2(source, records / name)


def reuse_grab(source, run, calibration):
    source = source.resolve()
    require(source.is_relative_to(RUNS.resolve()) and not run.is_relative_to(source)
            and not source.is_relative_to(run), "Use two separate mixed-v2 condition directories")
    with experiment_lock("mixed-v2-reuse-grab", run):
        verify_run(run, calibration, "grab")
        records = source / "records"
        saved = load(records / "calibration.json")
        # These fields describe allocation, or its release, and do not enter collection.
        ignored = {"objective", "coefficient", "objective_definition", "domain_weight", "mixed_lock_sha256"}
        require({k:v for k,v in saved.items() if k not in ignored} ==
                {k:v for k,v in calibration.items() if k not in ignored}, "Grab model, inputs or collection settings differ")
        require(saved["mixed_lock_sha256"] == sha(records / "mixed-lock.json") and
                saved["mixed_lock_sha256"] in {sha(HERE / n) for n in ("mixed-lock.json", "reference/legacy-coeff-lock.json", "reference/legacy-normalized-lock.json")},
                "Use a collection from this release or the preceding coefficient release")
        status = load(records / "grab.json")
        require(status["calibration_identity_sha256"] == sha(records / "calibration.json"), "Donor identity mismatch")
        audit = verify_stage(source, "grab", saved)
        run.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run.parent, prefix=".reuse-grab-") as tmp:
            staged = Path(tmp) / "run"
            save_identity(staged, calibration)
            for layer in audit["layers"].values():
                for entry in (layer, *layer["histograms"].values()):
                    rel = Path(entry["path"])
                    require(not rel.is_absolute() and ".." not in rel.parts, "Expected a relative grab artifact path")
                    src = output_path(source) / rel
                    dst = output_path(staged) / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copyfile(src, dst)
            staged_records = staged / "records"
            shutil.copyfile(records / "grab-audit.json", staged_records / "grab-audit.json")
            write(staged_records / "grab.json", {
                "stage": "grab", "status": "passed", "mode": "reused", "run_dir": str(run),
                "source_run": str(source), "source_calibration_sha256": sha(records / "calibration.json"),
                "source_grab_record_sha256": sha(records / "grab.json"), "audit_sha256": status["audit_sha256"],
                "calibration_identity_sha256": sha(staged_records / "calibration.json"), "imported_utc": stamp()})
            verify_stage(staged, "grab", calibration)
            if run.exists():
                run.rmdir()  # Only an empty destination is accepted.
            staged.rename(run)
    print("MIXED_GRAB_REUSED", source, "->", run, flush=True)


def execute_calibration(args, run, model_path, rows, calibration, environment):
    import numpy as np
    import torch
    from collect import collect_layers
    from mixed_allocate import allocate_layers
    records, output = run / "records", output_path(run)
    with experiment_lock("mixed-v2-" + args.stage, run):
        verify_run(run, calibration, args.stage)
        if args.stage == "grab":
            save_identity(run, calibration)
        collection = verify_stage(run, "grab", calibration) if args.stage == "allocate" else None
        record = {"stage": args.stage, "status": "running", "started_utc": stamp(), "run_dir": str(run),
                  "objective": args.objective, "sample_count": len(rows), "total_tokens": args.budget,
                  "python": sys.executable, "calibration_identity_sha256": sha(records / "calibration.json")}
        started = time.monotonic()
        log = records / f"{args.stage}-{record['started_utc']}.log"
        write(records / f"{args.stage}.json", record)
        with preserve_output(log):
            try:
                write(records / f"{args.stage}-{record['started_utc']}.environment.json",
                      {"preflight": environment, "cgroup_limits": host_limits()})
                freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
                (records / f"{args.stage}-{record['started_utc']}.pip-freeze.txt").write_text(freeze, encoding="utf-8")
                random.seed(1234)
                np.random.seed(1234)
                torch.manual_seed(1234)
                torch.cuda.manual_seed_all(1234)
                torch.set_num_threads(4)
                torch.cuda.reset_peak_memory_stats()
                sys.path.insert(0, str(RUNTIME))
                from utils.utils import get_sparse_model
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
                    allocate_layers(model, output, collection, audit_path,
                                    calibration["domains"], calibration["lengths"], objective_spec(args.objective, args.coefficient),
                                    sha(records / "grab-audit.json"))
                verify_sources()
                record.update(status="passed", audit_sha256=sha(audit_path),
                              peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                              peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                print(f"MIXED_{args.stage.upper()}_PASSED samples=40 tokens=18000", flush=True)
            except BaseException as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                raise
            finally:
                record.update(elapsed_seconds=time.monotonic()-started, log=str(log))
                write(records / f"{args.stage}.json", record)


def main():
    args = parse_arguments()
    os.environ.update(USE_TF="0", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    verify_sources()
    run = run_location(args)
    model_path, config = model_location()
    rows, verification = inputs(args.domain, args.seed, args.budget)
    require(sha(model_path / "tokenizer.json") == load(CORPUS / "policy.json")["tokenizer_sha256"], "Model tokenizer changed")
    verify_hf_tokenization(rows, model_path)
    calibration = identity(args, rows, model_path, config)
    if args.stage == "eval" and (run / "records/calibration.json").is_file():
        saved = load(run / "records/calibration.json")
        # A finished v2-format allocation keeps its creation lock. Eval consumes its checked tables.
        old_locks = (HERE / f"reference/legacy-{version}-lock.json" for version in ("v2", "unified", "worst", "coeff", "normalized"))
        if any(saved.get("mixed_lock_sha256") == sha(path) for path in old_locks):
            require(sha(run / "records/mixed-lock.json") == saved["mixed_lock_sha256"], "Archived lock differs")
            calibration["mixed_lock_sha256"] = saved["mixed_lock_sha256"]
    if args.stage != "check":
        verify_run(run, calibration, args.stage)
        if not args.execute:
            print(json.dumps({"status": "plan_only", "stage": args.stage, "run_dir": str(run),
                              "objective": args.objective, "sample_count": len(rows), "total_tokens": args.budget,
                              "next": "Add --execute to run this stage"}, indent=2))
            return
        if args.reuse_grab_from:
            reuse_grab(args.reuse_grab_from, run, calibration)
            return
        ensure_idle_gpu()
    if args.stage == "eval":
        subprocess.run([sys.executable, str(ROOT / "reproduction/run.py"), "eval", "--run-dir", str(run),
                        "--sparsity", str(args.sparsity), "--execute"], check=True, cwd=ROOT)
        verify_sources()
        return
    from preflight import check
    environment = check(strict=True)
    if args.stage == "check":
        report = {"status": "passed", "domain": args.domain, "seed": args.seed, "budget_tokens": args.budget,
                  "objective": args.objective, "sample_count": len(rows), "run_dir": str(run),
                  "input_verification": verification, "preflight": environment, "calibration": calibration,
                  "full_7b_execution_validated": False}
        if args.report:
            write(args.report.resolve(), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    execute_calibration(args, run, model_path, rows, calibration, environment)


if __name__ == "__main__":
    main()
