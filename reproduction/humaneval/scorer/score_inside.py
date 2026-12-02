"""Entrypoint ONLY for the isolated Docker container, not the research Pod."""
import hashlib
import importlib.metadata
import os
import shutil
from pathlib import Path

from common import (DATA_NAME, EVALPLUS_VERSION, read_json, read_jsonl, summarize_results,
                    validate_data, validate_ids, write_json)


def main():
    if os.geteuid() == 0 or os.environ.get("HE_ISOLATED_SCORER") != "1":
        raise RuntimeError("Use score_docker.py; do not run this on the research host")
    if importlib.metadata.version("evalplus") != EVALPLUS_VERSION:
        raise RuntimeError("Unexpected EvalPlus version")
    prompts, _ = validate_data(Path("/data"))
    samples = read_jsonl("/input/samples.jsonl")
    validate_ids(samples)
    if any(set(row) != {"task_id", "completion"} for row in samples):
        raise ValueError("Expected completion JSONL")
    out = Path("/out")
    target = out / "samples.jsonl"
    if (out / "samples_eval_results.json").exists():
        raise FileExistsError("Refusing EvalPlus's implicit previous-result reuse")
    shutil.copyfile("/input/samples.jsonl", target)
    shutil.copyfile("/opt/scorer-pip-freeze.txt", out / "scorer-pip-freeze.txt")
    shutil.copyfile("/opt/scorer-patches.json", out / "scorer-patches.json")
    os.environ["HUMANEVAL_OVERRIDE_PATH"] = str(Path("/data") / DATA_NAME)
    # Import only after setting the override; EvalPlus reads it at import time.
    from evalplus.evaluate import evaluate
    evaluate(dataset="humaneval", samples=str(target), base_only=False, parallel=1,
             test_details=False, min_time_limit=1.0, gt_time_limit_factor=4.0)
    results = read_json(out / "samples_eval_results.json")
    expected_hash = hashlib.md5((Path("/data") / DATA_NAME).read_bytes()).hexdigest()
    if results.get("hash") != expected_hash:
        raise ValueError("EvalPlus used the wrong dataset")
    by_id = {row["task_id"]: row for row in samples}
    for prompt in prompts:
        values = results["eval"][prompt["task_id"]]
        if len(values) != 1 or values[0]["solution"] != prompt["prompt"] + by_id[prompt["task_id"]]["completion"]:
            raise ValueError("Scored program differs from saved completion")
    summary = summarize_results(results)
    write_json(out / "summary.json", summary)
    print(f"SCORE_COMPLETE {summary}", flush=True)


if __name__ == "__main__":
    main()
