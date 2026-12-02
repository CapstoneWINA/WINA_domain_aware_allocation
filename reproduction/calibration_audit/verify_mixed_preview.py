"""Independently verify mixed preview inputs; no GPU, model, or candidate code execution."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "data/calibration_sets/domain-v1"
COUNTS = {"general": 14, "math": 13, "code": 13}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def profile(rows):
    dims = {}
    for row in rows:
        for key, value in row["dimensions"].items():
            dims.setdefault(key, Counter())[str(value)] += 1
    return {"examples": len(rows), "tokens": sum(r["n_tokens"] for r in rows),
            "tail_tokens": sum(r["tail_tokens"] for r in rows),
            "answer_touch_tokens": sum(r["answer_touch_tokens"] for r in rows),
            "answer_tokens_in_tail": sum(r["answer_tokens_in_tail"] for r in rows),
            "lengths": [r["n_tokens"] for r in rows],
            "dimensions": {k: dict(v) for k, v in dims.items()},
            "audit_flags": dict(Counter(f for r in rows for f in r["audit_flags"]))}


def verify(directory, check_sources=False):
    import tokenizers
    from tokenizers import Tokenizer

    manifest, policy = load(directory / "manifest.json"), load(directory / "policy.json")
    parent_manifest, parent_policy = load(PARENT / "manifest.json"), load(PARENT / "policy.json")
    check(sha(directory / "policy.json") == manifest["policy_sha256"], "Mixed policy hash mismatch")
    check(manifest["parent_manifest"]["path"] == (PARENT / "manifest.json").relative_to(ROOT).as_posix(), "Unexpected parent manifest")
    check(sha(PARENT / "manifest.json") == manifest["parent_manifest"]["sha256"], "Parent manifest changed")
    check(sha(PARENT / "policy.json") == manifest["parent_policy"]["sha256"] == parent_manifest["policy_sha256"], "Parent policy changed")
    check(policy["seed"] == manifest["seed"] == 42, "Wrong seed")
    check(policy["domain_examples"] == COUNTS and policy["domain_tokens"] == {d: 6000 for d in COUNTS}, "Wrong domain quotas")
    check(policy["total_examples"] == 40 and policy["total_tokens"] == 18000, "Wrong mixed totals")
    check(policy["serialization"] == parent_policy["serialization"] == "Question:\n{question}\n\nAnswer:\n{answer}", "Wrong format")
    for key in ("model", "model_variant", "tokenizer_revision", "tokenizer_sha256", "calibration_batch_size", "input_length_min", "input_length_max", "wina_last_fraction", "dev_split"):
        check(policy[key] == parent_policy[key], f"Protocol changed: {key}")
    for key in ("add_special_tokens", "append_eos", "chat_template", "truncation", "padding", "packing"):
        check(policy[key] is parent_policy[key] is False, f"Unexpected input transform: {key}")
    tokenizer_path = ROOT / manifest["tokenizer"]["path"]
    check(sha(tokenizer_path) == manifest["tokenizer"]["sha256"] == policy["tokenizer_sha256"], "Tokenizer changed")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    parent_rows, parent_lines = {}, {}
    for domain in COUNTS:
        relative = f"{domain}/seed-42/b18000.jsonl"
        path = PARENT / relative
        check(manifest["parent_inputs"][domain]["path"] == path.relative_to(ROOT).as_posix(), "Wrong parent input path")
        check(sha(path) == manifest["parent_inputs"][domain]["sha256"] == parent_manifest["files"][relative]["sha256"], "Parent input changed")
        parent_lines[domain] = path.read_bytes().splitlines()
        parent_rows[domain] = [json.loads(line) for line in parent_lines[domain]]
    check({p.relative_to(directory).as_posix() for p in directory.rglob("*.jsonl")} == {"seed-42/b18000.jsonl"}, "Unexpected extra/missing input JSONL")
    path = directory / "seed-42/b18000.jsonl"
    lines = path.read_bytes().splitlines()
    rows = [json.loads(line) for line in lines]
    check(len(rows) == 40, "Mixed corpus must contain 40 QA")
    check(Counter(r["domain"] for r in rows) == COUNTS, "Mixed domain counts differ")
    seen_ids, seen_questions = set(), set()
    for position, row in enumerate(rows):
        domain, sid = row["domain"], row["sample_id"]
        check(row == parent_rows[domain][position], f"Parent record changed: {sid}")
        check(lines[position] == parent_lines[domain][position], f"Parent JSON payload changed: {sid}")
        check(row["position"] == position and row["selection_seed"] == 42 and row["budget_tokens"] == 18000, "Wrong row metadata")
        check(sid not in seen_ids, "Duplicate sample ID")
        seen_ids.add(sid)
        q, a = row["question"], row["answer"]
        check(isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip(), "Empty QA")
        text = "Question:\n" + q + "\n\nAnswer:\n" + a
        qhash = digest(normalized(q))
        check(row["text"] == text and row["text_sha256"] == digest(text), "Text/serialization mismatch")
        check(row["question_sha256"] == qhash and qhash not in seen_questions, "Duplicate/invalid question hash")
        seen_questions.add(qhash)
        split = int.from_bytes(hashlib.sha256(("budget-dev-v1:" + qhash).encode()).digest()[:8], "big") % 10
        check(split >= 2 and row["split"] == "calibration", "Dev-partition sample selected")
        encoding = tokenizer.encode(text, add_special_tokens=False)
        check(row["input_ids"] == encoding.ids, f"Independent retokenization mismatch: {sid}")
        check(row["input_ids_sha256"] == digest(json.dumps(encoding.ids, separators=(",", ":"))), "Token hash mismatch")
        n = len(encoding.ids)
        check(row["n_tokens"] == n and 128 <= n <= 1024, "Invalid token count")
        check(row["tail_tokens"] == n - 3 * n // 4, "Invalid tail count")
        answer_start = len("Question:\n" + q + "\n\nAnswer:\n")
        check(row["answer_start_char"] == answer_start, "Invalid answer boundary")
        check(row["answer_touch_tokens"] == sum(end > answer_start for _, end in encoding.offsets), "Answer token count mismatch")
        check(row["answer_tokens_in_tail"] == sum(end > answer_start for _, end in encoding.offsets[3*n//4:]), "Answer tail count mismatch")
        check(not set(row["audit_flags"]) & set(parent_policy["selection_exclusions"]), "Forbidden source flag")
        check(not row["reference_phrase_review"] and sid not in parent_policy["reviewed_record_exclusions"], "Excluded reference/review record")
        if domain == "code":
            check(not set(row["audit_flags"]) & set(parent_policy["code_structure_excluded_flags"]), "Excluded code structure flag")
        if domain == "math":
            check(a.strip().casefold() not in parent_policy["math_missing_solution_sentinels"], "Missing math solution")
        expected_sample = {"position": position, "domain": domain, "sample_id": sid, "n_tokens": n,
                           "parent_path": manifest["parent_inputs"][domain]["path"], "parent_position": position,
                           **{k: row[k] for k in ("question_sha256", "text_sha256", "input_ids_sha256")}}
        check(manifest["samples"][position] == expected_sample, "Manifest sample lineage mismatch")
    check(len(manifest["samples"]) == 40, "Manifest sample count mismatch")
    lengths = [r["n_tokens"] for r in rows]
    check(sum(lengths) == 18000, "Wrong total token count")
    check(all(lengths == [r["n_tokens"] for r in parent_rows[d]] for d in COUNTS), "Global length vector changed")
    for lo, hi, count in ((128, 255, 2), (256, 383, 14), (384, 511, 14), (512, 767, 8), (768, 1024, 2)):
        check(sum(lo <= n <= hi for n in lengths) == count, "Global length bin quota changed")
    profiles = {}
    for domain in COUNTS:
        selected = [r for r in rows if r["domain"] == domain]
        profiles[domain] = profile(selected)
        check(profiles[domain]["tokens"] == 6000, "Wrong domain token budget")
        check(profiles[domain] == manifest["domain_profiles"][domain], "Domain profile mismatch")
        check([r["position"] for r in selected] == manifest["domain_slot_indices_zero_based"][domain], "Slot assignment mismatch")
    tails = [p["tail_tokens"] for p in profiles.values()]
    check(max(tails) - min(tails) <= 1, "Unbalanced tail tokens")
    expected_spec = {"sha256": sha(path), "bytes": path.stat().st_size, **profile(rows)}
    check(manifest["files"] == {"seed-42/b18000.jsonl": expected_spec}, "Mixed file manifest mismatch")
    dev_hashes, dev_ids = set(), set()
    for domain in COUNTS:
        dev_path = PARENT / f"dev/{domain}.jsonl"
        check(manifest["dev_inputs"][domain]["path"] == dev_path.relative_to(ROOT).as_posix(), "Wrong dev path")
        check(sha(dev_path) == manifest["dev_inputs"][domain]["sha256"] == parent_manifest["files"][f"dev/{domain}.jsonl"]["sha256"], "Dev input changed")
        dev_rows = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines()]
        check(len(dev_rows) == 20, "Wrong dev size")
        dev_hashes.update(digest(normalized(r["question"])) for r in dev_rows)
        dev_ids.update(r["sample_id"] for r in dev_rows)
    check(not dev_hashes & seen_questions and not dev_ids & seen_ids, "Calibration/dev overlap")
    check(manifest["sources"] == parent_manifest["sources"], "Source identities changed")
    result = {"status": "passed", "scope": "Input integrity only; no GPU or benchmark performance validation",
              "seed": 42, "examples": 40, "total_tokens": 18000, "domain_profiles": profiles,
              "exact_parent_json_payloads_preserved": 40, "independently_retokenized_QA": 40,
              "tokenizer_version": tokenizers.__version__, "tokenizer_sha256": sha(tokenizer_path),
              "duplicate_sample_ids": 0, "duplicate_normalized_questions": 0,
              "calibration_dev_question_or_id_overlap": 0, "dev_examples_checked": 60,
              "matching_global_length_vector_and_order": "passed", "matching_length_bin_quotas": "passed",
              "domain_tail_token_spread": max(tails) - min(tails), "truncated_examples": 0, "padding_tokens": 0,
              "source_check": "not requested", "reference_check": "inherited parent exclusions; not independently rescanned",
              "jsonl_sha256": sha(path), "manifest_sha256": sha(directory / "manifest.json"),
              "verifier_sha256": sha(__file__)}
    if check_sources:
        import pyarrow
        from verify_calibration_inputs import check_originals, check_references
        unique = {r["sample_id"]: r for r in rows}
        result["source_check"] = {"status": "passed", "selected_original_QA_compared": check_originals(unique, parent_manifest), "pyarrow_version": pyarrow.__version__}
        result["reference_check"] = check_references(PARENT, unique)
    from build_mixed_preview import build_artifacts
    regenerated = build_artifacts()
    # The public repository omits review documents; frozen inputs remain mandatory.
    regenerated = {name: content for name, content in regenerated.items()
                   if Path(name).suffix.lower() != ".md"}
    check(all((directory / name).read_bytes() == content for name, content in regenerated.items()), "Seed-42 reproduction differs")
    result["seed42_reproducibility"] = {"status": "passed", "byte_identical_artifacts": sorted(regenerated)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "data/calibration_sets/mixed-v1-preview")
    parser.add_argument("--deps", type=Path, default=ROOT / "tmp/mixed-domain-validation-deps")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    if args.deps.is_dir():
        sys.path.insert(0, str(args.deps.resolve()))
    directory = args.directory.resolve()
    result = verify(directory, args.check_sources)
    destination = directory / "validation.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"MIXED_PREVIEW_VERIFIED {destination}")


if __name__ == "__main__":
    main()
