"""Plan by default; --execute runs one original-settings stage and preserves its records."""
import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from preflight import ROOT, check

SPARSITIES = (0.25, 0.4, 0.5, 0.65)


def make_command(stage, model, output, sparsity):
    if stage == "baseline":
        return ["eval.py", "--base_model", model, "--save_path", str(output / "teal/Qwen-2.5-7B"),
                "--sparsity", "0", "--sparse_mode", "teal", "--mask_by", "topk"]
    wina = str(output / "wina/Qwen-2.5-7B")
    if stage == "grab":
        return ["wina/grab_acts.py", "--model_name", model, "--output_path", wina,
                "--sparse_mode", "wina", "--transform"]
    if stage == "allocate":
        return ["wina/greedyopt.py", "--model_name", model, "--output_path", wina,
                "--sparse_mode", "wina", "--model_type", "Qwen-2.5-7B", "--transform"]
    if stage == "eval" and sparsity in SPARSITIES:
        return ["eval.py", "--base_model", model, "--save_path", wina, "--sparsity", str(sparsity),
                "--sparse_mode", "wina", "--mask_by", "topk", "--greedy", "--transform"]
    raise ValueError("eval requires --sparsity 0.25, 0.4, 0.5 or 0.65")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "grab", "allocate", "eval"])
    parser.add_argument("--sparsity", type=float, choices=SPARSITIES)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/qwen25-official-001")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.stage != "eval" and args.sparsity is not None:
        parser.error("--sparsity is only used with eval")
    model_file = ROOT / "reproduction/model-path.txt"
    model = model_file.read_text(encoding="utf-8").strip() if model_file.exists() else "<PINNED_QWEN_MODEL_PATH>"
    run_dir = args.run_dir.resolve()
    for path in (str(run_dir), model):
        if "," in path or "=" in path:
            parser.error("The vendored harness cannot safely parse commas or '=' in paths")
    command = make_command(args.stage, model, run_dir / "outputs", args.sparsity)
    print("Official script arguments:", shlex.join([sys.executable, *command]), flush=True)
    print("Runtime: official commit plus the recorded Qwen compatibility patch.", flush=True)
    if not args.execute:
        print("Plan only. Add --execute on the prepared Linux GPU host.")
        return
    check(strict=True)
    model_path = Path(model)
    if not (model_path / "config.json").is_file():
        raise RuntimeError("Run assets.py --download-model on THIS machine first")
    lock_path = ROOT / "reproduction/assets-lock.json"
    assets = json.loads(lock_path.read_text(encoding="utf-8"))
    if model_path.name != assets["model"]["revision"]:
        raise RuntimeError("Model path does not match the pinned snapshot revision")
    run_dir.mkdir(parents=True, exist_ok=True)
    records = run_dir / "records"
    records.mkdir(exist_ok=True)
    stage = args.stage if args.stage != "eval" else f"eval-{args.sparsity}"
    status_file = records / f"{stage}.json"
    if status_file.exists():
        old = json.loads(status_file.read_text(encoding="utf-8"))
        if old.get("status") == "passed" or not args.retry_failed:
            raise RuntimeError(f"Stage already attempted: {status_file}. A failed stage needs --retry-failed.")
    prerequisite = {"allocate": "grab", "eval": "allocate"}.get(args.stage)
    if prerequisite:
        previous = records / f"{prerequisite}.json"
        if not previous.exists() or json.loads(previous.read_text(encoding="utf-8")).get("status") != "passed":
            raise RuntimeError(f"Complete {prerequisite} in this same --run-dir first")
    runtime = ROOT / "runtime/wina"
    active_lock = runtime / ".reproduction-active.lock"
    try:
        descriptor = os.open(active_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Another stage is active. After an interrupted host, inspect the recorded PID before removing the stale lock.") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump({"pid": os.getpid(), "stage": stage, "run_dir": str(run_dir)}, file)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record = {"stage": stage, "status": "running", "started_utc": stamp, "command": command,
              "python": sys.executable, "run_dir": str(run_dir)}
    started = time.monotonic()
    try:
        identity = {name: hashlib.sha256((ROOT / "reproduction" / name).read_bytes()).hexdigest()
                    for name in ("source-lock.json", "assets-lock.json", "requirements.txt")}
        identity_file = records / "identity.json"
        if identity_file.exists() and json.loads(identity_file.read_text(encoding="utf-8")) != identity:
            raise RuntimeError("Source/data/dependency profile changed; start a new run directory")
        identity_file.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
        for name in identity:
            shutil.copy2(ROOT / "reproduction" / name, records / name)
        record["identity"] = identity
        status_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
        (records / f"{stage}-{stamp}.pip-freeze.txt").write_text(freeze, encoding="utf-8")
        shared_result = runtime / "outputs/lm_eval_harness.json"
        shared_result.parent.mkdir(parents=True, exist_ok=True)
        if args.stage in ("baseline", "eval") and shared_result.exists():
            shutil.move(str(shared_result), str(records / f"{stage}-{stamp}.previous-harness.json"))
        env = os.environ.copy()
        env.update(HF_HOME=str(ROOT / "cache/huggingface"), USE_TF="0", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        invocation = [sys.executable, str(ROOT / "reproduction/pinned_entrypoint.py"),
                      "--repo", str(runtime), "--assets", str(lock_path),
                      "--dataset-log", str(records / f"{stage}-{stamp}.datasets.jsonl"), *command]
        with (records / f"{stage}-{stamp}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(invocation, cwd=runtime, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        record["returncode"] = code
        if code:
            raise RuntimeError(f"Official script failed with exit code {code}; see the preserved log")
        if args.stage in ("baseline", "eval"):
            if not shared_result.exists():
                raise RuntimeError("Script exited successfully but full harness result is missing")
            shutil.copy2(shared_result, records / f"{stage}-{stamp}.harness.json")
        record["status"] = "passed"
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        status_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        active_lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
