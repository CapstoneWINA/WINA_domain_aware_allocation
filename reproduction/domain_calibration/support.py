"""Provenance and frozen-input checks for the separate domain calibration runner."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNTIME = ROOT / "runtime/wina"
CORPUS = ROOT / "data/calibration_sets/domain-v1"
sys.path.insert(0, str(ROOT / "reproduction"))
sys.path.insert(0, str(ROOT / "reproduction/calibration_audit"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path, normalized=False):
    path = Path(path)
    if normalized:
        return hashlib.sha256(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def verify_addon():
    lock = load(HERE / "addon-lock.json")
    for group, base in (("addon_sources", ROOT), ("runtime_sources", RUNTIME)):
        for relative, expected in lock[group].items():
            path = (base / relative).resolve()
            require(path.is_relative_to(base.resolve()), "Lock path escapes workspace")
            require(path.is_file() and sha(path, normalized=True) == expected, f"Source hash mismatch: {path}")
    require(sha(CORPUS / "manifest.json") == lock["corpus_manifest_sha256"], "Frozen corpus manifest changed")
    return lock


def model_location():
    path = Path((ROOT / "reproduction/model-path.txt").read_text(encoding="utf-8").strip())
    assets = load(ROOT / "reproduction/assets-lock.json")
    require(path.name == assets["model"]["revision"], "Unexpected model snapshot")
    config = load(path / "config.json")
    require(config.get("model_type") == "qwen2" and config.get("num_hidden_layers") == 28 and config.get("hidden_size") == 3584,
            "Expected Qwen2.5-7B Base architecture")
    index = load(path / "model.safetensors.index.json")
    for name in set(index["weight_map"].values()):
        shard = path / name
        require(Path(name).name == name and shard.is_file() and shard.stat().st_size > 0, f"Missing model shard: {name}")
    return path, config


def load_inputs(domain, seed, budget, tokenizer_path):
    from verify_calibration_inputs import verify
    verification = verify(CORPUS.resolve(), tokenizer_path, check_sources=False)
    manifest = load(CORPUS / "manifest.json")
    relative = f"{domain}/seed-{seed}/b{budget}.jsonl"
    require(relative in manifest["files"], f"Unknown calibration condition: {relative}")
    spec = manifest["files"][relative]
    require(spec["split"] == "calibration", "Dev input must not be used for calibration")
    path = CORPUS / relative
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(rows) in (20, 40, 80) and len(rows) == spec["examples"], "Unexpected sample count")
    return rows, spec, verification


def verify_hf_tokenization(rows, model_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True, trust_remote_code=False)
    for row in rows:
        actual = tokenizer(row["text"], add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        require(actual == row["input_ids"], f"AutoTokenizer differs: {row['sample_id']}")


def base_identity():
    return {name: sha(ROOT / "reproduction" / name) for name in ("source-lock.json", "assets-lock.json", "requirements.txt")}


def calibration_identity(domain, seed, budget, spec, model_path, config):
    return {"protocol": "wina-domain-calibration-v1", "domain": domain, "calibration_seed": seed,
            "budget_tokens": budget, "sample_count": spec["examples"], "input_sha256": spec["sha256"],
            "manifest_sha256": sha(CORPUS / "manifest.json"), "policy_sha256": sha(CORPUS / "policy.json"),
            "addon_lock_sha256": sha(HERE / "addon-lock.json"), "model_revision": model_path.name,
            "model_config_sha256": sha(model_path / "config.json"), "num_layers": config["num_hidden_layers"],
            "hidden_size": config["hidden_size"], "dtype": "float16", "transform": True,
            "sparse_mode": "wina", "calibration_mask_by": "threshold", "evaluation_mask_by": "topk",
            "sample_ids": spec["sample_ids"], "lengths": spec["lengths"], "tail_tokens": spec["tail_tokens"],
            "last_fraction": 0.25, "base_step_size": 0.025, "target_sparsity": 0.66,
            "execution_seed": 1234, "cpu_threads": 4, "baseline_identity": base_identity(),
            "algorithm_note": "Original histogram and greedy process_layer; full manifest count instead of stored first 20; no gradient tracking"}


def ensure_idle_gpu():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, check=True)
    require(not result.stdout.strip(), "GPU compute process already running; finish it before calibration")


@contextlib.contextmanager
def experiment_lock(stage, run):
    path = RUNTIME / ".reproduction-active.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Active or stale lock: {path}. Inspect its recorded process; do not remove blindly.") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "stage": "domain-"+stage, "run_dir": str(run)}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


class Tee(io.TextIOBase):
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


@contextlib.contextmanager
def preserve_output(path):
    with path.open("x", encoding="utf-8", newline="\n") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            yield


def host_limits():
    names = ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpuset.cpus.effective", "/sys/fs/cgroup/memory.max")
    result = {}
    for name in names:
        try:
            result[name] = Path(name).read_text().strip()
        except OSError:
            result[name] = None
    return result
