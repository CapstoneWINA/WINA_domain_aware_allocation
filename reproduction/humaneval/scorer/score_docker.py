"""Cross-platform host CLI. Generated code runs only in restricted Docker containers."""
import argparse
import csv
import datetime
import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from common import (CONDITIONS, digest, read_json, read_jsonl, validate_data,
                    validate_ids, write_json)

HERE = Path(__file__).resolve().parent
TAG = "wina-heplus-scorer:0.3.1-findzero-fix1"


def docker(*args, capture=False):
    return subprocess.run(["docker", *args], check=True, text=True, encoding="utf-8",
                          errors="replace", capture_output=capture)


def build():
    docker("build", "--tag", TAG, str(HERE))
    image = json.loads(docker("image", "inspect", TAG, capture=True).stdout)[0]
    write_json(HERE / "scorer-image.json", {
        "image_id": image["Id"], "architecture": image["Architecture"],
        "os": image["Os"], "created": image["Created"],
        "build_files": {name: digest(HERE / name) for name in
                        ("Dockerfile", "common.py", "score_inside.py", "patch_evalplus.py",
                         "test_evalplus_oracle.py")}})
    print(f"SCORER_IMAGE_READY {image['Id']}")


def score(case_name, scores, image, data, cases):
    _, dataset = validate_data(data)
    if case_name == "canonical":
        source = data / "canonical.jsonl"
    else:
        source = cases / case_name / "samples.jsonl"
        case_manifest = read_json(source.parent / "manifest.json")
        status = read_json(source.parent / "status.json")
        if case_manifest["dataset_sha256"] != dataset["sha256"]:
            raise ValueError("Generation and evaluation dataset mismatch")
        if status.get("status") != "complete" or digest(source) != status["samples_sha256"]:
            raise ValueError("Incomplete or changed generation")
    validate_ids(read_jsonl(source))
    identity = {"image_id": image["image_id"], "samples_sha256": digest(source),
                "dataset_sha256": dataset["sha256"], "parallel": 1,
                "min_time_limit": 1.0, "gt_time_limit_factor": 4.0,
                "docker_cpus": 2, "docker_memory": "6g", "memory_per_program": 4294967296}
    destination = scores / case_name
    if destination.exists():
        if (destination / "score-manifest.json").exists() and (destination / "complete.json").exists():
            if read_json(destination / "score-manifest.json") == identity:
                complete = read_json(destination / "complete.json")
                if (complete["summary_sha256"] != digest(destination / "summary.json")
                        or complete["result_sha256"] != digest(destination / "samples_eval_results.json")):
                    raise ValueError("Changed score summary or per-task results")
                print(f"SCORE_ALREADY_COMPLETE {case_name}")
                return
        raise FileExistsError(f"Incomplete/incompatible score folder: {destination}. Preserve it and use another --scores directory")
    if case_name != "canonical":
        sanity = read_json(scores / "canonical/summary.json")
        canonical_identity = read_json(scores / "canonical/score-manifest.json")
        if (sanity["he_passed"] != 164 or sanity["heplus_passed"] != 164
                or canonical_identity["image_id"] != identity["image_id"]
                or canonical_identity["dataset_sha256"] != identity["dataset_sha256"]):
            raise RuntimeError("Canonical scorer test must pass 164/164 in this scoring environment")
    destination.mkdir(parents=True)
    # The mount contains ONLY this scoring attempt's expendable outputs.
    if os.name != "nt":
        destination.chmod(0o777)
    write_json(destination / "score-manifest.json", identity)
    container_name = f"he-score-{uuid.uuid4().hex[:12]}"
    command = ["docker", "run", "--rm", "--name", container_name, "--network", "none",
               "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--pids-limit", "128", "--cpus", "2", "--memory", "6g", "--memory-swap", "6g",
               "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=1073741824", "--shm-size", "256m",
               "--env", "HE_ISOLATED_SCORER=1", "--env", "EVALPLUS_MAX_MEMORY_BYTES=4294967296",
               "--mount", f"type=bind,source={data.resolve()},target=/data,readonly",
               "--mount", f"type=bind,source={source.resolve()},target=/input/samples.jsonl,readonly",
               "--mount", f"type=bind,source={destination.resolve()},target=/out",
               image["image_id"]]
    with (destination / "score.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"Scoring failed; inspect {destination / 'score.log'}")
        except BaseException:
            subprocess.run(["docker", "stop", "--time", "3", container_name], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            process.wait()
            raise
    summary = read_json(destination / "summary.json")
    if case_name == "canonical" and (summary["he_passed"] != 164 or summary["heplus_passed"] != 164):
        raise RuntimeError("Canonical test FAILED; do not use model scores")
    write_json(destination / "complete.json", {"summary_sha256": digest(destination / "summary.json"),
        "result_sha256": digest(destination / "samples_eval_results.json"),
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})


def summarize(scores):
    rows = []
    dense_path = scores / "dense/summary.json"
    dense = read_json(dense_path) if (scores / "dense/complete.json").exists() else None
    for sparsity, name in CONDITIONS.items():
        folder = scores / name
        if (folder / "complete.json").exists():
            complete = read_json(folder / "complete.json")
            if complete["summary_sha256"] != digest(folder / "summary.json"):
                raise ValueError(f"Changed score summary: {folder}")
            summary = read_json(folder / "summary.json")
            rows.append({"condition": name, "target_sparsity": sparsity, **summary,
                         "heplus_loss_from_dense_pp":
                         100 * (dense["heplus_pass_at_1"] - summary["heplus_pass_at_1"]) if dense else None})
    if not rows:
        print("No completed model scores yet")
        return
    with (scores / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Condition | Target sparsity | HE pass@1 (%) | HE+ pass@1 (%) | HE+ loss vs dense (pp) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        loss = row["heplus_loss_from_dense_pp"]
        loss_text = "N/A" if loss is None else f"{loss:.2f}"
        lines.append(f"| {row['condition']} | {row['target_sparsity']:.2f} | "
                     f"{100 * row['he_pass_at_1']:.2f} | {100 * row['heplus_pass_at_1']:.2f} | {loss_text} |")
    (scores / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "score", "summary"])
    parser.add_argument("--case", choices=["canonical", "all", *CONDITIONS.values()], default="all")
    parser.add_argument("--scores", type=Path, default=HERE / "scores")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--run", type=Path, default=HERE / "cases", help="Directory containing wina-s025 etc.")
    args = parser.parse_args()
    if args.action == "summary":
        summarize(args.scores)
        return
    if not shutil.which("docker"):
        raise RuntimeError("Docker CLI missing. Install/start Docker Desktop (Linux containers) or use a Docker Linux host")
    server_os = docker("info", "--format", "{{.OSType}}", capture=True).stdout.strip()
    if server_os != "linux":
        raise RuntimeError("Docker must run Linux containers")
    if args.action == "build":
        build()
        return
    image = read_json(HERE / "scorer-image.json")
    for name, expected in image["build_files"].items():
        if digest(HERE / name) != expected:
            raise RuntimeError("Scorer source changed after build; use a new scoring campaign")
    cases = ["canonical", *[name for name in CONDITIONS.values()
                            if (args.run / name / "samples.jsonl").exists()]] if args.case == "all" else [args.case]
    for name in cases:
        score(name, args.scores, image, args.data, args.run)
    summarize(args.scores)


if __name__ == "__main__":
    main()
