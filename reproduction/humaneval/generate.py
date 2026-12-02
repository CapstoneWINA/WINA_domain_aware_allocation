"""Generate code with the pinned WINA loader; NEVER execute generated code here."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from common import (CONDITIONS, STOP_TEXTS, digest, read_json, trim_completion,
                    validate_data, write_json, write_jsonl)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNTIME = ROOT / "runtime/wina"


@contextlib.contextmanager
def experiment_lock():
    path = RUNTIME / ".reproduction-active.lock"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Experiment already active or stale lock needs inspection: {path}") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "stage": "humaneval-generation"}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def runtime_hashes():
    return {str(path.relative_to(RUNTIME)): digest(path)
            for folder in ("wina", "utils")
            for path in sorted((RUNTIME / folder).rglob("*.py"))}


def load_completed(case, prompts, identity):
    completed = {}
    expected = {row["task_id"] for row in prompts}
    for path in sorted((case / "items").glob("*.json")):
        row = read_json(path)
        task = row["task_id"]
        if task not in expected or task in completed or row["identity"] != identity:
            raise ValueError(f"Invalid or incompatible saved generation: {path}")
        if not isinstance(row.get("completion"), str):
            raise ValueError(f"Missing completion: {path}")
        completed[task] = row
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparsity", type=float, choices=CONDITIONS, required=True)
    parser.add_argument("--limit", type=int, default=164)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/qwen25-heplus-001")
    parser.add_argument("--data", type=Path, default=ROOT / "cache/humanevalplus-v0.1.10")
    parser.add_argument("--allocation-run", type=Path, default=ROOT / "runs/qwen25-official-001")
    args = parser.parse_args()
    if not 1 <= args.limit <= 164:
        parser.error("--limit must be 1..164; use a separate --run for smoke tests")
    sys.path.insert(0, str(ROOT / "reproduction"))
    from preflight import check
    preflight = check(strict=True)
    prompts, data_manifest = validate_data(args.data)
    prompts = prompts[:args.limit]
    sparse = args.sparsity > 0
    model_path = Path((ROOT / "reproduction/model-path.txt").read_text(encoding="utf-8").strip())
    assets = read_json(ROOT / "reproduction/assets-lock.json")
    if model_path.name != assets["model"]["revision"]:
        raise ValueError("Model snapshot does not match assets-lock.json")
    config = read_json(model_path / "config.json")
    if config.get("model_type") != "qwen2" or config.get("num_hidden_layers") != 28:
        raise ValueError("Expected the pinned Qwen2.5-7B architecture")
    weight_index = read_json(model_path / "model.safetensors.index.json")
    for name in set(weight_index["weight_map"].values()):
        if not (model_path / name).is_file() or (model_path / name).stat().st_size == 0:
            raise FileNotFoundError(f"Missing weight shard: {name}")
    lookup = args.allocation_run / "outputs/wina/Qwen-2.5-7B/lookup"
    allocation = {}
    if sparse:
        if read_json(args.allocation_run / "records/allocate.json").get("status") != "passed":
            raise ValueError("Original allocation must have status=passed")
        original_identity = read_json(args.allocation_run / "records/identity.json")
        for name in ("source-lock.json", "assets-lock.json", "requirements.txt"):
            if original_identity[name] != digest(ROOT / "reproduction" / name):
                raise ValueError(f"Allocation source/environment profile mismatch: {name}")
        allocation = {f"layer-{i}/results.csv": digest(lookup / f"layer-{i}/results.csv")
                      for i in range(28)}
    case = args.run / CONDITIONS[args.sparsity]
    with experiment_lock():
        import numpy as np
        import torch
        import transformers
        from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

        manifest = {
            "protocol": "wina-heplus-direct-completion-v1", "limit": args.limit,
            "model": assets["model"], "model_config_sha256": digest(model_path / "config.json"),
            "dataset_sha256": data_manifest["sha256"], "sparsity": args.sparsity,
            "sparse_mode": "wina" if sparse else "teal", "mask_by": "topk",
            "greedy_allocation": sparse, "transform": sparse,
            "allocation_sha256": allocation, "runtime_sha256": runtime_hashes(),
            "runner_sha256": {name: digest(HERE / name) for name in ("generate.py", "common.py")},
            "packages": preflight["packages"], "python": preflight["python"],
            "seeds": {"python": 0, "numpy": 1234, "torch": 1234},
            "prompt": "verbatim prompt field; no chat template; no test/solution",
            "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": 1024,
                         "batch_size": 1, "use_cache": True, "stop_texts": STOP_TEXTS,
                         "dtype": "float16", "postprocess": "earliest stop; preserve indentation"}}
        identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        case.mkdir(parents=True, exist_ok=True)
        manifest_path = case / "manifest.json"
        if manifest_path.exists() and read_json(manifest_path) != manifest:
            raise ValueError("Protocol/environment changed. Use a NEW --run; do not overwrite manifest")
        write_json(manifest_path, manifest)
        (case / "items").mkdir(exist_ok=True)
        completed = load_completed(case, prompts, identity)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        attempt = {"started_utc": stamp, "preflight": preflight,
                   "resume_completed": len(completed), "identity": identity,
                   "allocation_path": str(lookup.resolve()) if sparse else None}
        write_json(case / f"attempt-{stamp}.json", attempt)
        (case / f"packages-{stamp}.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True),
            encoding="utf-8")
        gpu = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
        (case / f"gpu-{stamp}.txt").write_text(gpu.stdout, encoding="utf-8")
        try:
            write_json(case / "status.json", {"status": "running", "completed": len(completed)})
            if len(completed) < len(prompts):
                random.seed(0)
                np.random.seed(1234)
                torch.manual_seed(1234)
                torch.cuda.manual_seed_all(1234)
                sys.path.insert(0, str(RUNTIME))
                from utils.utils import get_sparse_model, get_tokenizer, get_actual_model_sparsity
                print(f"LOAD_WINA_MODEL sparsity={args.sparsity} transform={sparse}", flush=True)
                model = get_sparse_model(str(model_path), device="cpu",
                    histogram_path=str(case / "histograms"), sparse_mode=manifest["sparse_mode"],
                    mask_by="topk", transform=sparse)
                if sparse:
                    model.load_greedy_sparsities(str(lookup), args.sparsity)
                else:
                    model.set_uniform_sparsity(0.0)
                model.half()
                model.eval()
                model.tie_weights()
                model.to("cuda:0")
                tokenizer = get_tokenizer(str(model_path))
                eos_ids = model.generation_config.eos_token_id
                if eos_ids is None:
                    eos_ids = tokenizer.eos_token_id
                settings = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=1024,
                    use_cache=True, eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
                    bos_token_id=tokenizer.bos_token_id)
                selected = []
                for layer in model.model.layers:
                    projs = {**layer.self_attn.sparse_fns, **layer.mlp.sparse_fns}
                    if set(projs) != {"q", "k", "v", "o", "gate", "up", "down"}:
                        raise ValueError("Sparse projection wiring does not match Qwen")
                    selected.append({name: float(fn.sparsity_level) for name, fn in projs.items()})
                actual = float(get_actual_model_sparsity(model))
                if (sparse and (not 0 < actual < 1 or abs(actual - args.sparsity) > 0.01)) or (not sparse and actual != 0):
                    raise ValueError(f"Unexpected assigned effective sparsity: {actual}")
                audit = {"model_class": type(model).__name__, "actual_sparsity": actual,
                         "attention": model.config._attn_implementation,
                         "projections": selected, "generation_config": settings.to_dict()}
                write_json(case / f"model-audit-{stamp}.json", audit)
                print(f"MODEL_READY effective_sparsity={actual:.9f}", flush=True)

                class StopOnContinuation(StoppingCriteria):
                    def __init__(self, prefix_length):
                        self.prefix_length = prefix_length

                    def __call__(self, input_ids, scores, **kwargs):
                        continuation = tokenizer.decode(input_ids[0, self.prefix_length:],
                            skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        return any(stop in continuation for stop in STOP_TEXTS)

                for prompt in prompts:
                    task = prompt["task_id"]
                    if task in completed:
                        continue
                    inputs = tokenizer(prompt["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda:0")
                    length = inputs.input_ids.shape[1]
                    if length + 1024 > config["max_position_embeddings"]:
                        raise ValueError(f"Prompt would exceed model context: {task}")
                    began = time.monotonic()
                    with torch.inference_mode():
                        output = model.generate(**inputs, generation_config=settings,
                            stopping_criteria=StoppingCriteriaList([StopOnContinuation(length)]))
                    new_tokens = output[0, length:].tolist()
                    raw = tokenizer.decode(new_tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)
                    completion, stop = trim_completion(raw)
                    eos_list = eos_ids if isinstance(eos_ids, list) else [eos_ids]
                    reason = "stop_text" if stop else ("eos" if new_tokens and new_tokens[-1] in eos_list
                                                       else "max_new_tokens" if len(new_tokens) == 1024 else "other")
                    row = {"task_id": task, "completion": completion, "raw_completion": raw,
                           "generated_token_ids": new_tokens, "generated_tokens": len(new_tokens),
                           "prompt_tokens": length, "stop_text": stop, "finish_reason": reason,
                           "generation_seconds": time.monotonic() - began, "identity": identity,
                           "attempt": stamp}
                    write_json(case / "items" / (task.replace("/", "_") + ".json"), row)
                    completed[task] = row
                    print(f"GENERATED {len(completed)}/{len(prompts)} {task} tokens={len(new_tokens)} finish={reason}", flush=True)
            ordered = [completed[row["task_id"]] for row in prompts]
            write_jsonl(case / "raw.jsonl", ordered)
            write_jsonl(case / "samples.jsonl",
                        [{"task_id": row["task_id"], "completion": row["completion"]} for row in ordered])
            write_json(case / "status.json", {"status": "complete", "completed": len(ordered),
                "samples_sha256": digest(case / "samples.jsonl"), "identity": identity,
                "max_length_finishes": sum(row["finish_reason"] == "max_new_tokens" for row in ordered)})
            print(f"GENERATION_COMPLETE {len(ordered)}/{len(prompts)} {case}", flush=True)
        except BaseException as exc:
            write_json(case / "status.json", {"status": "failed", "completed": len(completed),
                                               "error": repr(exc)})
            raise


if __name__ == "__main__":
    main()
