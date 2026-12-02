"""Held-out layer reconstruction on fixed QA and dense inputs, with deployed top-k allocations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile

from mixed_support import (CORPUS, HERE, ROOT, RUNTIME, checked_file, ensure_idle_gpu, experiment_lock,
                           load, model_location, output_path, require, sha, stamp, verify_hf_tokenization,
                           verify_sources, write)
from allocate import validate_lookup
from mixed_objective import COUNTS, DOMAINS, WEIGHTS
from weighted_objective import objective_spec

SPARSITIES = (0.25, 0.4, 0.5, 0.65)
METRIC = "dense-layer-input/topk/wina-tail25/layers-then-qa/v1"


def json_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def dev_inputs():
    calibration = json_rows(CORPUS / "seed-42/b18000.jsonl")
    ids = {r["sample_id"] for r in calibration}
    questions = {r["question_sha256"] for r in calibration}
    rows, hashes = [], {}
    for domain in DOMAINS:
        path = ROOT / f"data/calibration_sets/domain-v1/dev/{domain}.jsonl"
        group = json_rows(path)
        require(len(group) == 20, f"Expected 20 held-out {domain} QA")
        hashes[domain] = sha(path)
        for r in group:
            require(r["split"] == "dev" and r["domain"] == domain and len(r["input_ids"]) == r["n_tokens"], "Wrong dev row")
            require(r["sample_id"] not in ids and r["question_sha256"] not in questions, "Dev overlap")
            ids.add(r["sample_id"])
            questions.add(r["question_sha256"])
        rows.extend(group)
    return rows, hashes


def read_lookup(run):
    records = run / "records"
    cal = load(records / "calibration.json")
    record = load(records / "allocate.json")
    audit_path = records / "allocate-audit.json"
    require(record["status"] == "passed" and record["audit_sha256"] == sha(audit_path)
            and record["calibration_identity_sha256"] == sha(records / "calibration.json"), "Incomplete allocation or identity mismatch")
    audit = load(audit_path)
    references = [HERE / "mixed-lock.json", *HERE.glob("reference/legacy-*-lock.json")]
    require(cal["mixed_lock_sha256"] == sha(records / "mixed-lock.json") and
            any(sha(p) == cal["mixed_lock_sha256"] for p in references), "Unknown allocation implementation")
    require(cal["input_sha256"] == sha(CORPUS / "seed-42/b18000.jsonl") and cal["manifest_sha256"] == sha(CORPUS / "manifest.json")
            and cal["data_seed"] == 42 and cal["tokens"] == 18000 and audit["status"] == "passed", "Calibration mismatch")
    spec = audit["objective"]
    if cal["protocol"] == "wina-mixed-calibration-v1":
        require(spec in ("mean", "sum"), "Unexpected v1 objective")
    else:
        require(cal["protocol"] == "wina-mixed-calibration-v2" and spec == objective_spec(cal["objective"], cal.get("coefficient")),
                "Calibration objective/coefficient mismatch")
    require(cal["domains"] == audit["domains"] and Counter(audit["domains"]) == COUNTS and
            set(audit["layers"]) == {str(i) for i in range(28)}, "Wrong layer/domain count")
    hashes = {}
    for i in range(28):
        entry = audit["layers"][str(i)]["lookup"]
        require(entry["path"] == f"lookup/layer-{i}/results.csv", "Unexpected lookup path")
        path = checked_file(output_path(run), entry)
        validate_lookup(path)
        hashes[str(i)] = entry["sha256"]
    return cal, spec, hashes


def summarize(rows, per_qa):
    require(len(rows) == len(per_qa) and all(math.isfinite(v) and v >= 0 for v in per_qa), "Invalid dev errors")
    means = {}
    for domain in DOMAINS:
        group = [e for r, e in zip(rows, per_qa) if r["domain"] == domain]
        means[domain] = math.fsum(group)/len(group)
    mu = math.fsum(means.values())/len(means)
    return {"domains": means, "mean": mu, "max": max(means.values()),
            "std": math.sqrt(math.fsum((v-mu)**2 for v in means.values())/len(means))}


def measure(model, rows, tables, device="cuda"):
    import torch
    from wina.greedyopt import layer_forward, set_layer_sparsities, calculate_activation_error
    count = len(model.model.layers)
    errors = {s: [0.0]*len(rows) for s in tables}
    with torch.inference_mode():
        states = [model.model.embed_tokens(torch.tensor([r["input_ids"]], dtype=torch.long)).cpu() for r in rows]
        for index, layer in enumerate(model.model.layers):
            layer.to(device)
            set_layer_sparsities(layer, dict.fromkeys(WEIGHTS, 0.0))
            dense = [layer_forward(layer, x.to(device)).cpu() for x in states]
            for s, table in tables.items():
                set_layer_sparsities(layer, {proj: table[proj][index] for proj in WEIGHTS})
                for j, x in enumerate(states):
                    output = layer_forward(layer, x.to(device))
                    error = calculate_activation_error(dense[j].to(device), output, 0.25).item()
                    require(math.isfinite(error) and error >= 0, f"Invalid dev error at layer {index}")
                    errors[s][j] += error
            states = dense
            layer.cpu()
            print(f"DEV_LAYER {index+1}/{count}", flush=True)
    results = {}
    for s, totals in errors.items():
        values = [value/count for value in totals]
        results[str(s)] = {**summarize(rows, values), "per_qa": values}
    return results


def score(args):
    verify_sources()
    rows, hashes = dev_inputs()
    cal, spec, tables_hash = read_lookup(args.run_dir)
    if not args.execute:
        print(f"DEV_PLAN objective={spec} verified_lookups={len(tables_hash)} dev_QA={len(rows)} sparsities={SPARSITIES}")
        return
    import torch
    from preflight import check
    model_path, config = model_location()
    require(cal["model_revision"] == model_path.name and cal["model_config_sha256"] == sha(model_path / "config.json"), "Model differs from allocation")
    require(sha(model_path / "tokenizer.json") == load(CORPUS / "policy.json")["tokenizer_sha256"], "Wrong dev tokenizer")
    verify_hf_tokenization(rows, model_path)
    checks = (ROOT / "reproduction/checks").resolve()
    report = (args.report or checks / f"mixed-dev-{stamp()}.json").resolve()
    require(report.is_relative_to(checks) and report.suffix == ".json", "Save a new JSON under reproduction/checks")
    ensure_idle_gpu()
    with experiment_lock("mixed-dev", args.run_dir):
        require(not report.exists(), f"Report exists: {report}")
        environment = check(strict=True)
        torch.manual_seed(1234)
        torch.set_num_threads(4)
        sys.path.insert(0, str(RUNTIME))
        from utils.utils import get_layer_greedy_sparsities, get_sparse_model
        tables = {s: get_layer_greedy_sparsities([s]*config["num_hidden_layers"], str(output_path(args.run_dir)/"lookup")) for s in SPARSITIES}
        with tempfile.TemporaryDirectory(prefix="mixed-dev-") as scratch, torch.no_grad():
            model = get_sparse_model(str(model_path), device="cpu", histogram_path=scratch, sparse_mode="wina",
                                     mask_by="topk", torch_dtype=torch.float16, transform=True, local_files_only=True)
            model.eval()
            results = measure(model, rows, tables)
        profile = {"metric": METRIC, "dev_sha256": hashes, "sample_ids": [r["sample_id"] for r in rows],
                   "input_sha256": cal["input_sha256"], "model_config_sha256": cal["model_config_sha256"],
                   "model_revision": model_path.name, "sparsities": SPARSITIES, "scorer_lock": sha(HERE/"mixed-lock.json")}
        write(report, {"status": "passed", "profile": profile, "objective": spec, "lookup_sha256": tables_hash,
                       "run": str(args.run_dir.resolve()), "allocate_audit_sha256": sha(args.run_dir/"records/allocate-audit.json"),
                       "results": results, "environment": environment})
        for s, row in results.items():
            print(s, {k: row[k] for k in ("domains", "mean", "max", "std")})
        print("DEV_REPORT", report)


def compare(baseline, candidate, tolerance):
    require(math.isfinite(tolerance) and tolerance >= 0, "Invalid relative tolerance")
    profiles = [dict(report["profile"]) for report in (baseline, candidate)]
    # These two releases use the same dev inputs, measurement and summarization.
    locks = {sha(HERE / n) for n in ("reference/legacy-coeff-lock.json", "reference/legacy-normalized-lock.json", "mixed-lock.json")}
    if all(p.get("scorer_lock") in locks for p in profiles):
        for p in profiles:
            del p["scorer_lock"]
    require(baseline["status"] == candidate["status"] == "passed" and profiles[0] == profiles[1]
            and baseline["objective"] == "mean", "Pass matched dev reports and the mixed-mean baseline")
    require(set(baseline["results"]) == set(candidate["results"]) == {str(s) for s in SPARSITIES}, "Incomplete dev results")
    ratios = []
    passed_mean = True
    for s in SPARSITIES:
        base, new = baseline["results"][str(s)], candidate["results"][str(s)]
        require(base["mean"] > 0 and base["max"] > 0, "Undefined baseline ratio")
        mu = 100*(new["mean"]/base["mean"]-1)
        worst = 100*(new["max"]/base["max"]-1)
        print(f"{s:g}  mean_change={mu:+.3f}%  max_change={worst:+.3f}%  std={base['std']:.8g} -> {new['std']:.8g}")
        ratios.append(worst)
        passed_mean &= mu <= tolerance
    combined = math.fsum(ratios)/len(ratios)
    print(f"mean_guard_all_four={passed_mean}  avg_relative_worst_change={combined:+.3f}%")
    return passed_mean, combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("score")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--report", type=Path)
    run.add_argument("--execute", action="store_true")
    diff = sub.add_parser("compare")
    diff.add_argument("--baseline", type=Path, required=True)
    diff.add_argument("--candidate", type=Path, required=True)
    diff.add_argument("--mean-tolerance-pct", type=float, required=True)
    args = parser.parse_args()
    if args.action == "score":
        score(args)
    else:
        compare(load(args.baseline), load(args.candidate), args.mean_tolerance_pct)


if __name__ == "__main__":
    main()
