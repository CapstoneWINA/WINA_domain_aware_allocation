"""File/protocol helpers. This module never executes generated code."""
import hashlib
import json
import os
from pathlib import Path

DATA_VERSION = "v0.1.10"
EVALPLUS_VERSION = "0.3.1"
DATA_NAME = f"HumanEvalPlus-{DATA_VERSION}.jsonl"
DATA_URL = ("https://github.com/evalplus/humanevalplus_release/releases/download/"
            f"{DATA_VERSION}/HumanEvalPlus.jsonl.gz")
EXPECTED_IDS = {f"HumanEval/{i}" for i in range(164)}
STOP_TEXTS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
CONDITIONS = {0.0: "dense", 0.25: "wina-s025", 0.4: "wina-s040",
              0.5: "wina-s050", 0.65: "wina-s065"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_ids(rows, expected=EXPECTED_IDS):
    ids = [row["task_id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Task IDs missing, duplicated, or unexpected")


def validate_data(directory):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    for name, expected in manifest["sha256"].items():
        if Path(name).name != name or digest(directory / name) != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    if manifest["dataset_version"] != DATA_VERSION:
        raise ValueError("Unexpected dataset version")
    prompts = read_jsonl(directory / "prompts.jsonl")
    validate_ids(prompts)
    if any(set(row) != {"task_id", "prompt", "entry_point"} for row in prompts):
        raise ValueError("Generation input must contain only task_id/prompt/entry_point")
    return prompts, manifest


def trim_completion(text):
    # Match the fixed direct-completion protocol; preserve Python indentation.
    matches = [(text.index(stop), stop) for stop in STOP_TEXTS if stop in text]
    if not matches:
        return text, None
    position, stop = min(matches)
    return text[:position], stop


def summarize_results(results, expected=EXPECTED_IDS):
    records = results["eval"]
    if set(records) != set(expected):
        raise ValueError("Scored task set differs from the requested task set")
    base = plus = 0
    for task, values in records.items():
        if len(values) != 1:
            raise ValueError(f"Expected one completion per task: {task}")
        row = values[0]
        if any(row.get(key) not in {"pass", "fail", "timeout"}
               for key in ("base_status", "plus_status")):
            raise ValueError(f"Incomplete evaluation: {task}")
        base += row["base_status"] == "pass"
        plus += row["base_status"] == row["plus_status"] == "pass"
    count = len(records)
    return {"tasks": count, "he_passed": base, "heplus_passed": plus,
            "he_pass_at_1": base / count, "heplus_pass_at_1": plus / count,
            "he_minus_heplus_pp": 100 * (base - plus) / count}
