"""Inspect the runtime before downloading/running the 7B model."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check(strict=False):
    failures = []
    warnings = []
    versions = {}
    expected = {"torch": "2.4.0", "transformers": "4.50.0", "flash-attn": "2.6.1",
                "datasets": "3.5.0", "huggingface-hub": "0.29.3", "peft": "0.12.0"}
    for name, wanted in expected.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        versions[name] = actual
        if actual.split("+")[0] != wanted:
            failures.append(f"{name}: expected {wanted}, found {actual}")
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 11):
        failures.append("The full experiment profile requires Linux and Python 3.11")
    disk_gib = shutil.disk_usage(ROOT).free / 2**30
    if disk_gib < 80:
        warnings.append("Less than 80 GiB free disk; allow more room for model/data/activation caches")
    gpu = None
    ram = None
    try:
        import torch
        import psutil
        ram = psutil.virtual_memory().total / 2**30
        if ram < 60:
            warnings.append("Recommend at least 64 GB host RAM for this unmodified loading/transformation path")
        if not torch.cuda.is_available():
            failures.append("CUDA GPU unavailable")
        else:
            gpu = {"name": torch.cuda.get_device_name(0),
                   "total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
                   "compute_capability": torch.cuda.get_device_capability(0),
                   "torch_cuda": torch.version.cuda}
            if gpu["total_gib"] < 23:
                failures.append("Insufficient headroom for the chosen full 7B FP16/batch-8 profile; use a larger GPU")
            if gpu["total_gib"] < 70:
                warnings.append("Reference hardware is A100 80GB; lower memory is not a validated capacity target")
            if gpu["compute_capability"][0] < 8:
                failures.append("FlashAttention 2 profile requires Ampere or newer; a T4 does not qualify")
            if torch.version.cuda != "12.1":
                failures.append("This prepared Linux profile selects torch CUDA 12.1")
    except ImportError as exc:
        failures.append(str(exc))
    source_lock = ROOT / "reproduction/source-lock.json"
    if not source_lock.exists() or not (ROOT / "runtime/wina/.git").exists():
        failures.append("Run prepare_runtime.py first")
    else:
        lock = json.loads(source_lock.read_text(encoding="utf-8"))
        for name, key in [("self_attn.py", "runtime_attention_sha256"), ("mlp.py", "runtime_mlp_sha256")]:
            file = ROOT / "runtime/wina/wina" / name
            if not file.exists() or hashlib.sha256(file.read_bytes()).hexdigest() != lock[key]:
                failures.append(f"Runtime patch verification failed: {name}")
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT / "runtime/wina",
                                capture_output=True, text=True)
        if result.returncode or result.stdout.strip() != lock["upstream_commit"]:
            failures.append("Unexpected runtime Git commit")
        changed = subprocess.run(["git", "diff", "HEAD", "--name-only"], cwd=ROOT / "runtime/wina",
                                 capture_output=True, text=True, check=True)
        if set(changed.stdout.splitlines()) != {"wina/self_attn.py", "wina/mlp.py"}:
            failures.append("Runtime has unexpected tracked-file changes")
    report = {"python": platform.python_version(), "os": platform.platform(), "packages": versions,
              "gpu": gpu, "host_ram_gib": ram, "free_disk_gib": round(disk_gib, 1),
              "failures": failures, "warnings": warnings,
              "full_7b_execution_validated": False}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if strict and failures:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = check(False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.strict and report["failures"]:
        raise SystemExit(1)
