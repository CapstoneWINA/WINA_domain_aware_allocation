"""Standalone tiny CUDA regression; no automatic smoke stage in the v2 runner."""
import copy
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from mixed_support import ROOT, RUNTIME, experiment_lock, require, sha, verify_sources, write
from mixed_allocate import allocate_layers
from collect import collect_layers


def main():
    import torch
    verify_sources()
    require(torch.cuda.is_available(), "CUDA required for this standalone test")
    sys.path.insert(0, str(RUNTIME))
    from transformers import Qwen2Config
    from wina.model import Qwen2SparseForCausalLM
    from utils.tensor_transform import tensor_transform
    from wina import greedyopt
    from unittest.mock import patch
    torch.set_num_threads(1)
    config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                        attention_dropout=0, pad_token_id=0)
    config._attn_implementation = "sdpa"
    tokens = [[1+(i*11+j)%126 for j in range(8+i%5)] for i in range(40)]
    lengths = list(map(len, tokens))
    domains = ["general", "math", "code"]*13 + ["general"]

    def model(histograms, grabbing):
        torch.manual_seed(1234)
        result = Qwen2SparseForCausalLM(copy.deepcopy(config)).half().eval()
        result.build_sparse_layers(str(histograms), grabbing, "wina", "threshold", None)
        if not grabbing:
            result.reset_sparsities()
        tensor_transform(result)
        return result

    checks = ROOT / "reproduction/checks"
    checks.mkdir(parents=True, exist_ok=True)
    with experiment_lock("mixed-v2-test", checks), tempfile.TemporaryDirectory(prefix="mixed-v2-tiny-", dir=checks) as temporary:
        base = Path(temporary)
        collection = base / "collection"
        source = model(collection / "histograms", True)
        grab = collect_layers(source, tokens, collection, base / "grab.json")
        del source
        for objective in ("mean", "sum", "worst", {"name": "mean_max", "coefficient": 0.25},
                          {"name": "mean_std", "coefficient": 0.25},
                          {"name": "mean_max_normalized", "coefficient": 0.5}):
            label = objective if isinstance(objective, str) else objective["name"]
            output = base / label
            shutil.copytree(collection, output)
            target = model(output / "histograms", False)
            with patch.object(greedyopt, "layer_forward", wraps=greedyopt.layer_forward) as forwards:
                audit = allocate_layers(target, output, grab, base / f"{label}.json",
                                        domains, lengths, objective, sha(base / "grab.json"), target=0.002)
                require(forwards.call_count == 2*40*(1+2*(7+1)), "Not all 40 samples were evaluated")
            require(audit["status"] == "passed", "Tiny allocation failed")
            for index in range(2):
                first, trace = map(json.loads, (output / f"lookup/layer-{index}/candidates.jsonl").read_text().splitlines())
                require(trace["step"] == 1 and first["step"] == 0, "Expected two greedy steps")
                require(min(trace["candidates"], key=lambda item: item["objective"])["projection"] == trace["chosen"], "Wrong winner")
                if objective == "worst":
                    require(all(item["objective"] == max(item["domain_means"].values()) for item in trace["candidates"]), "Wrong worst-domain reduction")
                if label == "mean_max_normalized":
                    scales = trace["uniform_baseline"]["candidate_domain_scales"]
                    for domain, scale in scales.items():
                        require(scale == math.fsum(c["domain_means"][domain] for c in trace["candidates"])/len(trace["candidates"]),
                                "Wrong step scale")
                    require(all(c["objective"] == c["mean"] + .5*c["scaled_max"] for c in trace["candidates"]),
                            "Wrong normalized trace")
                elif isinstance(objective, dict):
                    field = "worst" if label == "mean_max" else "std"
                    require(trace["objective_type"] == objective and all(c["objective"] == c["mean"] + 0.25*c[field]
                            for c in trace["candidates"]), "Wrong coefficient trace")
            try:
                allocate_layers(target, output, grab, base / f"{label}.json", domains, lengths, objective, sha(base / "grab.json"), target=0.001)
            except ValueError as exc:
                require("already attempted" in str(exc), "Unexpected duplicate-run error")
            else:
                raise AssertionError("Duplicate allocation was allowed")
            del target
            torch.cuda.empty_cache()
        from score_dev import measure
        from mixed_objective import WEIGHTS
        target = Qwen2SparseForCausalLM(copy.deepcopy(config)).half().eval()
        target.build_sparse_layers(str(collection / "histograms"), False, "wina", "topk", None)
        target.reset_sparsities()
        tensor_transform(target)
        tables = {s: {p: [s]*2 for p in WEIGHTS} for s in (0.0, 0.5)}
        rows = [{"domain": domains[i], "input_ids": tokens[i]} for i in range(3)]
        dev = measure(target, rows, tables)
        require(dev["0.0"]["max"] == 0 and dev["0.5"]["mean"] > 0, "Tiny dev scorer did not distinguish dense/sparse")
    write(checks / "mixed-v2-cuda-test.json", {"status": "passed", "torch": torch.__version__,
          "gpu": torch.cuda.get_device_name(0), "samples": 40, "tiny_layers": 2, "full_7b_execution_validated": False})
    print("MIXED_V2_CUDA_TEST_PASSED (tiny model only)")


if __name__ == "__main__":
    main()
