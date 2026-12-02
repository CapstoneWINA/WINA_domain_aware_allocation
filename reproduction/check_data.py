"""Check locked calibration/tokenizer assets; --evaluation also checks benchmark loading."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface"))
    os.environ["USE_TF"] = "0"
    from datasets import load_dataset
    from transformers import AutoTokenizer
    lock = json.loads((ROOT / "reproduction/assets-lock.json").read_text(encoding="utf-8"))
    checks = ROOT / "reproduction/checks"
    checks.mkdir(parents=True, exist_ok=True)
    report = {"calibration": {}, "evaluation": {}, "errors": []}
    path = "tatsu-lab/alpaca"
    data = load_dataset(path, revision=lock["datasets"][path]["revision"])["train"]
    selected = data.shuffle(seed=42).skip(0).take(20)
    tokenizer = AutoTokenizer.from_pretrained(lock["model"]["id"], revision=lock["model"]["revision"],
                                             use_fast=True, trust_remote_code=True)
    samples = []
    for index, sample in enumerate(selected):
        ids = tokenizer(sample["text"], truncation=True, max_length=2048, padding=False)["input_ids"]
        samples.append({"selection_index": index, "text": sample["text"], "input_ids": ids})
    serialized = "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples)
    (checks / "calibration-20.jsonl").write_text(serialized, encoding="utf-8", newline="\n")
    report["calibration"] = {"dataset_revision": lock["datasets"][path]["revision"],
                             "model_revision": lock["model"]["revision"], "shuffle_seed": 42,
                             "samples": len(samples), "token_lengths": [len(row["input_ids"]) for row in samples],
                             "total_tokens": sum(len(row["input_ids"]) for row in samples),
                             "sample_file_sha256": hashlib.sha256(serialized.encode()).hexdigest()}
    if args.evaluation:
        configurations = [("piqa", None), ("allenai/ai2_arc", "ARC-Challenge"),
                          ("winogrande", "winogrande_xl"), ("hellaswag", None),
                          ("hails/mmlu_no_train", "abstract_algebra"), ("gsm8k", "main")]
        for dataset, config in configurations:
            try:
                loaded = load_dataset(dataset, name=config, revision=lock["datasets"][dataset]["revision"],
                                      trust_remote_code=True)
                report["evaluation"][dataset] = {"config": config, "splits": {k: len(v) for k,v in loaded.items()}}
            except Exception as exc:
                report["errors"].append({"dataset": dataset, "error": repr(exc)})
        try:
            import evaluate
            metric = evaluate.load(str(ROOT / "runtime/wina/lm_eval/metrics/exact_match"))
            result = metric.compute(predictions=["42"], references=["42"])
            if result["exact_match"] != 1:
                raise RuntimeError(f"Unexpected exact-match result: {result}")
            report["exact_match_metric"] = "passed"
        except Exception as exc:
            report["errors"].append({"metric": "exact_match", "error": repr(exc)})
        report["evaluation_scope"] = "six task families; one of the 57 MMLU subjects; not a scored benchmark"
    filename = "data-evaluation.json" if args.evaluation else "data-calibration.json"
    (checks / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
