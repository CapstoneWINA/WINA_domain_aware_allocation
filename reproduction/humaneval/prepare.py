"""Download fixed evaluation data or export completed runs; stdlib only."""
import argparse
import gzip
import json
import urllib.request
import zipfile
from pathlib import Path

from common import (CONDITIONS, DATA_NAME, DATA_URL, DATA_VERSION, EVALPLUS_VERSION,
                    digest, read_json, read_jsonl, validate_data, validate_ids,
                    write_json, write_jsonl)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        validate_data(directory)
        print("DATA_READY tasks=164 (existing checksums verified)")
        return
    print(f"Downloading {DATA_URL}", flush=True)
    with urllib.request.urlopen(DATA_URL, timeout=120) as response:
        raw = gzip.decompress(response.read())
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    validate_ids(rows)
    required = {"task_id", "prompt", "entry_point", "canonical_solution", "contract",
                "base_input", "plus_input", "atol"}
    if any(not required <= row.keys() for row in rows):
        raise ValueError("Unexpected HumanEval+ schema")
    rows.sort(key=lambda row: int(row["task_id"].split("/")[1]))
    # Keep release bytes verbatim for EvalPlus's own data hash.
    (directory / DATA_NAME).write_bytes(raw)
    write_jsonl(directory / "prompts.jsonl",
                [{key: row[key] for key in ("task_id", "prompt", "entry_point")} for row in rows])
    write_jsonl(directory / "canonical.jsonl",
                [{"task_id": row["task_id"], "completion": row["canonical_solution"]} for row in rows])
    write_json(directory / "manifest.json", {
        "dataset_version": DATA_VERSION, "evalplus_version": EVALPLUS_VERSION,
        "url": DATA_URL, "tasks": 164,
        "sha256": {name: digest(directory / name)
                   for name in (DATA_NAME, "prompts.jsonl", "canonical.jsonl")}})
    validate_data(directory)
    print("DATA_READY tasks=164")


def export_bundle(directory, run, destination):
    _, data_manifest = validate_data(directory)
    files = [(path, f"data/{path.name}") for path in directory.iterdir()
             if path.name in {DATA_NAME, "prompts.jsonl", "canonical.jsonl", "manifest.json"}]
    selected = []
    for name in CONDITIONS.values():
        case = run / name
        if not (case / "status.json").exists():
            continue
        status = read_json(case / "status.json")
        if status.get("status") != "complete" or status.get("completed") != 164:
            raise ValueError(f"Incomplete condition cannot be exported: {name}")
        manifest = read_json(case / "manifest.json")
        if manifest["dataset_sha256"] != data_manifest["sha256"] or manifest["limit"] != 164:
            raise ValueError(f"Dataset/protocol mismatch: {name}")
        samples = read_jsonl(case / "samples.jsonl")
        validate_ids(samples)
        if digest(case / "samples.jsonl") != status["samples_sha256"]:
            raise ValueError(f"Changed samples: {name}")
        selected.append(name)
        for path in case.iterdir():
            if path.is_file() and (path.suffix in {".json", ".jsonl", ".txt", ".log"}):
                files.append((path, f"cases/{name}/{path.name}"))
    if not selected:
        raise ValueError("No complete 164-task generation found; smoke output is not exportable")
    scorer = HERE / "scorer"
    for name in ("common.py", "score_inside.py", "score_docker.py", "Dockerfile", ".dockerignore",
                 "patch_evalplus.py", "test_evalplus_oracle.py"):
        files.append((scorer / name, name))
    if (scorer / "scorer-image.json").is_file():
        files.append((scorer / "scorer-image.json", "scorer-image.json"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally replacing a prior experimental export.
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
    print(f"EXPORT_READY {destination} conditions={','.join(selected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["data", "export"])
    parser.add_argument("--data", type=Path, default=ROOT / "cache/humanevalplus-v0.1.10")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/qwen25-heplus-001")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "data":
        prepare(args.data)
    else:
        if args.output is None:
            parser.error("export requires --output (new .zip path)")
        export_bundle(args.data, args.run, args.output)


if __name__ == "__main__":
    main()
