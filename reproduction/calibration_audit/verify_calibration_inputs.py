"""Verify frozen calibration inputs locally or on a Pod; never runs candidate code."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata

os.environ.setdefault("RAYON_NUM_THREADS", "2")
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = {"general": "no_robots", "math": "numina", "code": "magicoder"}
BINS = [(128, 255, 1), (256, 383, 7), (384, 511, 7), (512, 767, 4), (768, 1024, 1)]
SEEDS, BUDGETS = (42, 43, 44), (9000, 18000, 36000)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temp.replace(path)


def validate_records(records, spec, policy, tokenizer, cache):
    check(len(records) == spec["budget_tokens"] // 450, "Incorrect number of QA examples")
    seen = set()
    for position, row in enumerate(records):
        sid = row["sample_id"]
        q, a = row["question"], row["answer"]
        check(isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip(), f"Empty QA: {sid}")
        text = "Question:\n" + q + "\n\nAnswer:\n" + a
        check(row["text"] == text, f"Serialization altered: {sid}")
        check(row["text_sha256"] == digest(text), f"Text digest mismatch: {sid}")
        qhash = digest(normalized(q))
        check(row["question_sha256"] == qhash and qhash not in seen, f"Invalid/duplicate question: {sid}")
        seen.add(qhash)
        role = "dev" if int.from_bytes(hashlib.sha256(("budget-dev-v1:"+qhash).encode()).digest()[:8], "big") % 10 < 2 else "calibration"
        check(role == row["split"] == spec["split"], f"Partition leakage: {sid}")
        check(row["domain"] == spec["domain"] and row["selection_seed"] == spec["seed"], f"Wrong domain/seed: {sid}")
        check(row["position"] == position and row["budget_tokens"] == spec["budget_tokens"], f"Wrong position/budget: {sid}")
        if row["text_sha256"] not in cache:
            cache[row["text_sha256"]] = tokenizer.encode(text, add_special_tokens=False)
        encoding = cache[row["text_sha256"]]
        check(row["input_ids"] == encoding.ids, f"Actual token IDs differ: {sid}")
        check(row["input_ids_sha256"] == digest(json.dumps(encoding.ids, separators=(",", ":"))), f"Token digest mismatch: {sid}")
        n = len(encoding.ids)
        check(n == row["n_tokens"] and 128 <= n <= 1024, f"Invalid length: {sid}")
        check(row["tail_tokens"] == n-(3*n//4), f"Tail count incorrect: {sid}")
        start = len("Question:\n" + q + "\n\nAnswer:\n")
        check(row["answer_start_char"] == start, f"Wrong answer boundary: {sid}")
        check(row["answer_touch_tokens"] == sum(end > start for _, end in encoding.offsets), f"Answer count incorrect: {sid}")
        check(row["answer_tokens_in_tail"] == sum(end > start for _, end in encoding.offsets[3*n//4:]), f"Tail answer count incorrect: {sid}")
        check(not set(row["audit_flags"]) & set(policy["selection_exclusions"]), f"Forbidden overlap flag: {sid}")
        check(sid not in policy.get("reviewed_record_exclusions", {}), f"Excluded reviewed record selected: {sid}")
        check(not row["reference_phrase_review"], f"Unresolved reference anchor hit: {sid}")
        if row["domain"] == "code":
            check(not set(row["audit_flags"]) & set(policy.get("code_structure_excluded_flags", [])), f"Unresolved code structure flag: {sid}")
        if row["domain"] == "math":
            check(a.strip().casefold() not in policy.get("math_missing_solution_sentinels", []), f"Missing Math solution: {sid}")
    lengths = [r["n_tokens"] for r in records]
    check(sum(lengths) == spec["tokens"] == spec["budget_tokens"], "Token budget mismatch")
    check(lengths == spec["lengths"] and len(records) == spec["examples"], "Manifest counts differ")
    check([r["sample_id"] for r in records] == spec["sample_ids"], "Manifest order differs")
    for lo, hi, count in BINS:
        check(sum(lo <= n <= hi for n in lengths) == count * spec["budget_tokens"] // 9000, "Length bin quota differs")
    for key in ("tail_tokens", "answer_touch_tokens", "answer_tokens_in_tail"):
        check(sum(r[key] for r in records) == spec[key], f"Manifest aggregate differs: {key}")
    dims = {}
    for row in records:
        for key, value in row["dimensions"].items():
            dims.setdefault(key, Counter())[str(value)] += 1
    check({k: dict(v) for k,v in dims.items()} == spec["dimensions"], "Dimensions aggregate differs")
    check(dict(Counter(f for r in records for f in r["audit_flags"])) == spec["audit_flags"], "Flags aggregate differs")


def check_originals(unique, manifest):
    import pyarrow.parquet as pq
    counts = {}
    for domain, label in DOMAINS.items():
        source = manifest["sources"][label]
        path = ROOT / source["path"]
        check(file_hash(path) == source["sha256"], f"Original input hash mismatch: {domain}")
        expected = {sid:r for sid,r in unique.items() if r["domain"] == domain}
        found, count = set(), 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for original in batch.to_pylist():
                index = count
                count += 1
                sid = original["audit_sample_id"]
                if sid not in expected:
                    continue
                check(sid not in found, f"Original duplicate ID: {sid}")
                found.add(sid)
                r = expected[sid]
                if domain == "general":
                    check([x["role"] for x in original["messages"]] == ["user", "assistant"], f"Wrong original roles: {sid}")
                    q, a = [x["content"] for x in original["messages"]]
                    dims = {"category": original["category"]}
                else:
                    q, a = original["problem"], original["solution"]
                    dims = ({k:original[k] for k in ("source", "question_type", "problem_type")} if domain == "math" else
                            {"seed_lang":original["lang"], "solution_language":original["audit_solution_language"]})
                check(q == r["question"] and a == r["answer"], f"Original QA changed: {sid}")
                check(dims == r["dimensions"] and original["audit_flags"] == r["audit_flags"], f"Original metadata changed: {sid}")
                for key, value in {"pool_row_index": index, "source_row_index": original["audit_row_index"],
                                   "source_id": original["audit_source_id"], "source_file": original["audit_source_file"]}.items():
                    check(r["source"][key] == value, f"Original lineage differs: {sid}/{key}")
                for key in ("path", "sha256", "repo", "revision", "rows"):
                    check(r["source"][key] == source[key], f"Source identity differs: {sid}/{key}")
        check(found == set(expected) and count == source["rows"], f"Missing original records: {domain}")
        counts[domain] = len(found)
    return counts


def check_references(directory, unique):
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq
    questions, canonical, anchors = set(), set(), set()
    columns = {"piqa":"goal", "allenai___ai2_arc":"question", "winogrande":"sentence", "hellaswag":"ctx", "gsm8k":"question", "mmlu":"question"}
    def add_anchors(text):
        words = tuple(re.findall(r"[a-z0-9]+", normalized(text)))
        if len(words) >= 13:
            for start in {0, (len(words)-13)//2, len(words)-13}:
                anchors.add(words[start:start+13])
    for item in load(directory / "reference_inventory.json"):
        path = ROOT / item["path"]
        check(file_hash(path) == item["sha256"], f"Reference changed: {path}")
        if path.suffix == ".parquet":
            records = pq.read_table(path).to_pylist()
        elif path.suffix == ".arrow":
            with path.open("rb") as stream:
                records = ipc.open_stream(stream).read_all().to_pylist()
        else:
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        check(len(records) == item["rows"], "Reference rows differ")
        for row in records:
            if item["name"] == "humaneval_plus":
                questions.add(digest(normalized(row["prompt"])))
                canonical.add(digest(normalized(row["canonical_solution"])))
                add_anchors(row["prompt"])
                add_anchors(row["canonical_solution"])
            else:
                questions.add(digest(normalized(row[columns[item["name"]]])))
                add_anchors(row[columns[item["name"]]])
    for sid, row in unique.items():
        check(row["question_sha256"] not in questions | canonical, f"Exact reference question overlap: {sid}")
        check(digest(normalized(row["answer"])) not in canonical, f"Exact canonical solution overlap: {sid}")
        words = tuple(re.findall(r"[a-z0-9]+", normalized(row["text"])))
        check(not any(words[i:i+13] in anchors for i in range(max(0, len(words)-12))), f"Reference anchor overlap: {sid}")
    return {"exact_question_or_canonical_answer_matches": 0,
            "fixed_13_word_reference_anchor_matches": 0,
            "scope": "Pinned local references; not exhaustive semantic decontamination"}


def verify(directory, tokenizer_path, check_sources=False):
    manifest, policy = load(directory / "manifest.json"), load(directory / "policy.json")
    check(file_hash(directory / "policy.json") == manifest["policy_sha256"], "Policy hash mismatch")
    check(file_hash(tokenizer_path) == manifest["tokenizer_sha256"] == policy["tokenizer_sha256"], "Tokenizer hash mismatch")
    check(policy["serialization"] == "Question:\n{question}\n\nAnswer:\n{answer}", "Wrong serialization policy")
    for setting in ("padding", "truncation", "packing", "append_eos", "add_special_tokens", "chat_template"):
        check(policy[setting] is False, f"Unexpected policy: {setting}")
    expected_paths = {f"{d}/seed-{s}/b{b}.jsonl" for d in DOMAINS for s in SEEDS for b in BUDGETS} | {f"dev/{d}.jsonl" for d in DOMAINS}
    check(set(manifest["files"]) == expected_paths, "Missing or extra corpus files")
    check({p.relative_to(directory).as_posix() for p in directory.rglob("*.jsonl")} == expected_paths, "Unmanifested JSONL files")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    groups, unique, cache = {}, {}, {}
    for relative, spec in manifest["files"].items():
        parts = Path(relative).parts
        if parts[0] == "dev":
            check(spec["split"] == "dev" and spec["seed"] == 20261101 and spec["budget_tokens"] == 9000 and spec["domain"] == Path(parts[1]).stem, "Dev path/condition mismatch")
        else:
            check(spec["split"] == "calibration" and spec["domain"] == parts[0] and spec["seed"] == int(parts[1].split("-")[1]) and spec["budget_tokens"] == int(Path(parts[2]).stem[1:]), "Calibration path/condition mismatch")
        path = (directory / relative).resolve()
        check(path.is_relative_to(directory.resolve()), "Manifest path escapes corpus")
        check(file_hash(path) == spec["sha256"] and path.stat().st_size == spec["bytes"], f"Input file hash mismatch: {relative}")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        validate_records(records, spec, policy, tokenizer, cache)
        groups[relative] = records
        for row in records:
            canonical = {k:v for k,v in row.items() if k not in {"split", "selection_seed", "budget_tokens", "position"}}
            if row["sample_id"] in unique:
                check(unique[row["sample_id"]] == canonical, "Inconsistent source across budgets/seeds")
            unique[row["sample_id"]] = canonical
    for seed in SEEDS:
        for budget in BUDGETS:
            vectors = [[r["n_tokens"] for r in groups[f"{d}/seed-{seed}/b{budget}.jsonl"]] for d in DOMAINS]
            check(vectors[0] == vectors[1] == vectors[2], "Cross-domain length mismatch")
        for domain in DOMAINS:
            ids = [[r["sample_id"] for r in groups[f"{domain}/seed-{seed}/b{b}.jsonl"]] for b in BUDGETS]
            check(ids[0] == ids[1][:20] == ids[2][:20] and ids[1] == ids[2][:40], "Budgets not nested in order")
        all_hashes = [r["question_sha256"] for d in DOMAINS for r in groups[f"{d}/seed-{seed}/b36000.jsonl"]]
        check(len(set(all_hashes)) == len(all_hashes), "Repeated question across calibration domains")
    dev_vectors = [[r["n_tokens"] for r in groups[f"dev/{d}.jsonl"]] for d in DOMAINS]
    check(dev_vectors[0] == dev_vectors[1] == dev_vectors[2], "Dev length mismatch")
    dev_hashes = [r["question_sha256"] for d in DOMAINS for r in groups[f"dev/{d}.jsonl"]]
    calibration_hashes = {r["question_sha256"] for p,rs in groups.items() if not p.startswith("dev/") for r in rs}
    check(len(dev_hashes) == len(set(dev_hashes)), "Cross-domain dev duplicate")
    check(not set(dev_hashes) & calibration_hashes, "Calibration/dev leakage")
    check(len(unique) == manifest["unique_source_records"], "Unique source count mismatch")
    result = {"status":"passed", "scope":"Input/token/partition/lineage validation; no GPU or accuracy validation",
              "files":len(groups), "serialized_qa_occurrences":sum(map(len, groups.values())),
              "unique_source_records":len(unique), "independently_reencoded_texts":len(cache),
              "exact_token_budgets":"passed", "matching_individual_lengths":"passed", "length_bin_quotas":"passed",
              "nested_budget_sets":"passed", "within_set_question_duplicates":0, "calibration_dev_question_overlap":0,
              "truncated_examples":0, "padding_tokens":0,
              "tokenizer_sha256":file_hash(tokenizer_path), "verifier_sha256":file_hash(Path(__file__)),
              "source_check":"not requested; portable token/manifest checks only"}
    if check_sources:
        result["source_check"] = {"status":"passed", "original_rows_compared":check_originals(unique, manifest)}
        result["reference_check"] = check_references(directory, unique)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/calibration_sets/domain-v1")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "cache/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json")
    parser.add_argument("--check-sources", action="store_true", help="Also verify original filtered Parquet and pinned reference files (local)")
    parser.add_argument("--finalize", action="store_true", help="Mark corpus verified after full local source checks")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.finalize and not args.check_sources:
        parser.error("--finalize requires --check-sources")
    result = verify(args.input_dir.resolve(), args.tokenizer, args.check_sources)
    manifest_path = args.input_dir / "manifest.json"
    if args.finalize:
        manifest = load(manifest_path)
        manifest["status"] = "verified_inputs_runtime_adapter_pending"
        write_json(manifest_path, manifest)
    result["manifest_sha256"] = file_hash(manifest_path)
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
