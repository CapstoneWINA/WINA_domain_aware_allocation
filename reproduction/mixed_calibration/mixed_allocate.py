"""Unchanged mixed greedy calculation; one fresh allocation per run directory."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import time
from mixed_support import checked_file, require, sha, write
from mixed_objective import WEIGHTS, choose_candidate, effective
from weighted_objective import aggregate, apply_candidate_scale, is_normalized, select_normalized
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
                if is_normalized(objective):
                    winner, scales, scale_mean = select_normalized(trials, objective["coefficient"])
                sparsities = winner["sparsities"]
                current = effective(sparsities)
                baseline = evaluate(dict.fromkeys(WEIGHTS, current))
                if is_normalized(objective):
                    apply_candidate_scale(baseline, scales, scale_mean, objective["coefficient"])
                    baseline.update(candidate_domain_scales=scales, scale_mean=scale_mean)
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


def allocate_layers(model, output, collection, audit_path, domains, lengths,
                    objective, collection_hash, target=0.66):
    import torch
    output, audit_path = Path(output), Path(audit_path)
    require(not audit_path.exists() and not (output / "lookup").exists(), "Allocation already attempted; use a new --run-dir")
    count = len(model.model.layers)
    require(collection["status"] == "passed" and set(collection["layers"]) == {str(i) for i in range(count)}, "Incomplete collected layers")
    require(len(domains) == len(lengths), "Domain/input alignment mismatch")
    audit = {"status": "running", "objective": objective, "collection_audit_sha256": collection_hash,
             "domains": domains, "lengths": lengths, "target_sparsity": target,
             "base_step_size": 0.025, "last_fraction": 0.25, "sample_count": len(domains), "layers": {}}
    started = time.monotonic()
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            saved = collection["layers"][str(index)]
            path = checked_file(output, saved)
            for hist in saved["histograms"].values():
                checked_file(output, hist)
            tensors = torch.load(path, map_location="cpu", weights_only=True)
            details = inspect_activations(tensors, lengths, model.config.hidden_size, model.model.embed_tokens.weight.dtype)
            folder = output / "lookup" / f"layer-{index}"
            print(f"ALLOCATE layer={index} objective={objective} samples={len(domains)}", flush=True)
            process_layer(layer, tensors, domains, folder, objective, target)
            del tensors
            csv_path, trace = folder / "results.csv", folder / "candidates.jsonl"
            details["lookup"] = {"path": csv_path.relative_to(output).as_posix(), **validate_lookup(csv_path, target)}
            details["trace"] = {"path": trace.relative_to(output).as_posix(), "sha256": sha(trace)}
            audit["layers"][str(index)] = details
            write(audit_path, audit)
            torch.cuda.empty_cache()
    audit.update(status="passed", elapsed_seconds=time.monotonic()-started)
    write(audit_path, audit)
    return audit
