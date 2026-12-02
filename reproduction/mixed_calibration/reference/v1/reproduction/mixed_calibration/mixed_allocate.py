"""Layer-local WINA search with an explicit domain objective and resumable layers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

from mixed_support import checked_file, load, require, sha, stamp, write
from mixed_objective import WEIGHTS, aggregate, choose_candidate, effective
from collect import inspect_activations
from allocate import validate_lookup


def process_layer(layer, input_acts, domains, output, objective, target=0.66, step=0.025, device="cuda"):
    import torch
    from wina.greedyopt import calculate_activation_error, layer_forward, set_layer_sparsities
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sparsities = dict.fromkeys(WEIGHTS, 0.0)
    with torch.no_grad():
        layer = layer.to(device)
        set_layer_sparsities(layer, sparsities)
        targets = [layer_forward(layer, sample.to(device)).detach() for sample in input_acts]

        def evaluate(proposal):
            set_layer_sparsities(layer, proposal)
            errors = [calculate_activation_error(target, layer_forward(layer, sample.to(device)), 0.25)
                      for sample, target in zip(input_acts, targets)]
            return aggregate(torch.stack(errors).double().cpu().tolist(), domains, objective)

        with (output / "results.csv.partial").open("x", encoding="utf-8", newline="") as stream, \
             (output / "candidates.jsonl.partial").open("x", encoding="utf-8", newline="\n") as trace:
            writer = csv.writer(stream)
            writer.writerow(["Effective Sparsity", "Activation Error", "Baseline Error", *WEIGHTS])
            iteration = 0
            while effective(sparsities) < target:
                winner, trials = choose_candidate(sparsities, evaluate, step)
                sparsities = winner["sparsities"]
                current = effective(sparsities)
                baseline = evaluate(dict.fromkeys(WEIGHTS, current))
                writer.writerow([current, winner["objective"], baseline["objective"], *sparsities.values()])
                trace.write(json.dumps({"step": iteration, "effective_sparsity": current, "objective_type": objective,
                                        "chosen": winner["projection"], "candidates": trials, "uniform_baseline": baseline},
                                       allow_nan=False) + "\n")
                stream.flush()
                trace.flush()
                print(f"ALLOCATE step={iteration} effective={current:.8f} selected={winner['projection']} "
                      f"objective={winner['objective']:.8g} domains={winner['domain_means']}", flush=True)
                iteration += 1
            set_layer_sparsities(layer, sparsities)
        del targets
        layer.to("cpu")
    for name in ("results.csv", "candidates.jsonl"):
        (output / (name + ".partial")).replace(output / name)


def allocate_layers(model, collection_output, output, collection, audit_path, domains, lengths,
                    objective, collection_hash, resume=False, target=0.66):
    import torch
    count = len(model.model.layers)
    require(set(collection["layers"]) == {str(i) for i in range(count)}, "Incomplete collected layers")
    require(len(domains) == len(lengths), "Domain/input alignment mismatch")
    contract = {"objective": objective, "collection_audit_sha256": collection_hash,
                "domains": domains, "lengths": lengths, "target_sparsity": target,
                "base_step_size": 0.025, "last_fraction": 0.25, "sample_count": len(domains)}
    audit = {"status": "running", **contract, "layers": {}}
    if audit_path.exists():
        require(resume, "Existing allocation audit requires --resume")
        audit = load(audit_path)
        require(all(audit[key] == value for key, value in contract.items()), "Resume contract changed")
        require(set(audit["layers"]) <= {str(i) for i in range(count)}, "Unknown saved layer")
        audit["status"] = "running"
    started = time.monotonic()
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            if str(index) in audit["layers"]:
                previous = audit["layers"][str(index)]
                for entry in (previous["lookup"], previous["trace"]):
                    checked_file(output, entry)
                validate_lookup(output / previous["lookup"]["path"], target)
                print(f"ALLOCATION_LAYER_ALREADY_COMPLETE {index}", flush=True)
                continue
            saved = collection["layers"][str(index)]
            path = checked_file(collection_output, saved)
            for hist in saved["histograms"].values():
                checked_file(collection_output, hist)
            tensors = torch.load(path, map_location="cpu", weights_only=True)
            details = inspect_activations(tensors, lengths, model.config.hidden_size, model.model.embed_tokens.weight.dtype)
            folder = output / "lookup" / f"layer-{index}"
            if folder.exists():
                require(resume, "Existing partial allocation requires --resume")
                archive = output / "attempts" / f"layer-{index}-{stamp()}"
                archive.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(archive)
            print(f"ALLOCATE layer={index} objective={objective} samples={len(domains)}", flush=True)
            process_layer(layer, tensors, domains, folder, objective, target)
            del tensors
            csv_path, trace = folder / "results.csv", folder / "candidates.jsonl"
            details["lookup"] = {"path": csv_path.relative_to(output).as_posix(), **validate_lookup(csv_path, target)}
            details["trace"] = {"path": trace.relative_to(output).as_posix(), "sha256": sha(trace)}
            audit["layers"][str(index)] = details
            write(audit_path, audit)
            torch.cuda.empty_cache()
    audit.update(status="passed", last_attempt_seconds=time.monotonic()-started)
    write(audit_path, audit)
    return audit
