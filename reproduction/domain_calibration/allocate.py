"""Use the original greedy optimizer with a checked, explicit full sample count."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import time

from collect import inspect_activations
from support import load, require, sha, write


def validate_lookup(path, target=0.66):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(bool(rows), f"Empty lookup: {path}")
    expected = {"Effective Sparsity", "Activation Error", "Baseline Error", "q", "k", "v", "o", "gate", "up", "down"}
    require(set(rows[0]) == expected, f"Unexpected lookup columns: {path}")
    previous = -1.0
    weights = {"q":1, "k":1/7, "v":1/7, "o":1, "gate":5.2857, "up":5.2857, "down":5.2857}
    for row in rows:
        values = {k:float(v) for k,v in row.items()}
        require(all(math.isfinite(x) for x in values.values()), "Nonfinite allocation values")
        effective = values["Effective Sparsity"]
        require(previous < effective < 1 and all(0 <= values[k] <= 1+1e-9 for k in weights), "Invalid allocation sparsities")
        weighted = sum(weights[k]*values[k] for k in weights)/sum(weights.values())
        require(abs(weighted-effective) < 1e-8, "Incorrect reported effective sparsity")
        require(values["Activation Error"] >= 0 and values["Baseline Error"] >= 0, "Negative error")
        previous = effective
    require(previous >= target, "Incomplete greedy search")
    return {"rows":len(rows), "max_effective_sparsity":previous, "sha256":sha(path)}


def allocate_layers(model, output, collection_audit, audit_path, expected_count, lengths, target=0.66, step=0.025):
    import torch
    from wina.greedyopt import process_layer
    output = Path(output)
    require(collection_audit["status"] == "passed", "Collection incomplete")
    require(set(collection_audit["layers"]) == {str(i) for i in range(len(model.model.layers))}, "Missing collected layers")
    require(expected_count == len(lengths), "Invalid allocation sample count")
    require(not (output / "lookup").exists(), "Lookup output already exists; use a new run directory after a failed attempt")
    audit = {"status":"running", "sample_size_argument":expected_count, "target_sparsity":target,
             "base_step_size":step, "last_fraction":0.25, "layers":{}}
    started = time.monotonic()
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            record = collection_audit["layers"][str(index)]
            path = output / record["path"]
            require(sha(path) == record["sha256"], f"Saved activation changed: layer {index}")
            tensors = torch.load(path, map_location="cpu", weights_only=True)
            details = inspect_activations(tensors, lengths, model.config.hidden_size, model.model.embed_tokens.weight.dtype)
            del tensors
            for hist in record["histograms"].values():
                require(sha(output / hist["path"]) == hist["sha256"], f"Histogram changed: layer {index}")
            print(f"ALLOCATE layer={index} verified_examples={expected_count} tokens={sum(lengths)}", flush=True)
            # The upstream function's [:sample_size] now covers the entire verified list.
            process_layer(layer, "Qwen-2.5-7B", index, target, step, 0.25, str(output), expected_count)
            lookup = output / "lookup" / f"layer-{index}" / "results.csv"
            details["lookup"] = {"path":lookup.relative_to(output).as_posix(), **validate_lookup(lookup, target)}
            audit["layers"][str(index)] = details
            write(audit_path, audit)
    audit.update(status="passed", elapsed_seconds=time.monotonic()-started)
    write(audit_path, audit)
    return audit
