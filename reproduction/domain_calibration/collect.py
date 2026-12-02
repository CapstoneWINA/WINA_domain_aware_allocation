"""Layerwise collection with the official WINA model and histogram methods."""
from __future__ import annotations

import gc
from pathlib import Path
import time

from support import require, sha, write


def inspect_activations(tensors, lengths, hidden_size, dtype=None):
    import torch
    require(isinstance(tensors, list) and len(tensors) == len(lengths), "Activation count mismatch; first-20 truncation is forbidden")
    for index, (tensor, length) in enumerate(zip(tensors, lengths)):
        require(isinstance(tensor, torch.Tensor) and list(tensor.shape) == [1, length, hidden_size], f"Activation shape mismatch: input {index}")
        require(tensor.device.type == "cpu", "Saved activations must be on CPU")
        require(dtype is None or tensor.dtype == dtype, "Activation dtype changed")
        require(bool(torch.isfinite(tensor).all()), f"Nonfinite activations: input {index}")
    return {"examples": len(tensors), "tokens": sum(lengths), "lengths": list(lengths),
            "tail_tokens": sum(n-int(0.75*n) for n in lengths), "hidden_size": hidden_size,
            "dtype": str(tensors[0].dtype), "shapes_and_finiteness": "passed"}


def atomic_save(tensors, path):
    import torch
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensors, temporary)
    temporary.replace(path)


def collect_layers(model, token_rows, output, audit_path, device="cuda"):
    """Preserve the original <100-example histogram schedule; save every input."""
    import torch
    output = Path(output)
    lengths = [len(ids) for ids in token_rows]
    require(2 <= len(token_rows) <= 80 and min(lengths) > 1, "Supported collection count is 2..80, with sequence length >1")
    acts = output / "activations"
    acts.mkdir(parents=True, exist_ok=False)
    model.eval()
    dtype = model.model.embed_tokens.weight.dtype
    hidden_size = model.config.hidden_size
    audit = {"status": "running", "sample_count": len(lengths), "total_tokens": sum(lengths), "layers": {}}
    started = time.monotonic()
    with torch.no_grad():
        hidden_states = [model.model.embed_tokens(torch.tensor(ids, dtype=torch.long).unsqueeze(0)).cpu() for ids in token_rows]
        positions = [torch.arange(n, dtype=torch.long).unsqueeze(0) for n in lengths]
        for index in range(len(model.model.layers)):
            layer = model.model.layers[index].to(device)
            details = inspect_activations(hidden_states, lengths, hidden_size, dtype)
            path = acts / f"act_{index}.pt"
            atomic_save(hidden_states, path)
            details.update(path=path.relative_to(output).as_posix(), sha256=sha(path), bytes=path.stat().st_size)
            print(f"COLLECT layer={index} saved_examples={len(lengths)} tokens={sum(lengths)}", flush=True)
            for position in range(len(hidden_states)):
                hidden_states[position] = layer(hidden_states[position].to(device), None, positions[position].to(device),
                                                None, False, False, None)[0].detach().cpu()
            histogram_records = {}
            for name, module, expected in (("self_attn", layer.self_attn.activation_module, {"q", "k", "v", "o"}),
                                           ("mlp", layer.mlp.activation_module, {"gate", "up", "down"})):
                require(set(module.activations) == expected, f"Unexpected collected projections: {name}")
                for projection, chunks in module.activations.items():
                    require(len(chunks) == len(lengths) and [int(x.shape[0]) for x in chunks] == lengths,
                            f"Histogram did not see every input: layer={index}/{projection}")
                # All supported sets are below 100 examples: same single flush as upstream.
                module.find_histogram()
                for tensor in module.histograms.values():
                    require(bool(torch.isfinite(tensor).all()), f"Nonfinite histogram layer={index}/{name}")
                module.save_histogram()
                hist_path = Path(module.file_path) / "histograms.pt"
                histogram_records[name] = {"path": hist_path.relative_to(output).as_posix(), "sha256": sha(hist_path),
                                           "examples": len(lengths), "tokens": sum(lengths)}
                del module.activations
            details["histograms"] = histogram_records
            audit["layers"][str(index)] = details
            write(audit_path, audit)
            model.model.layers[index] = None
            del layer
            gc.collect()
            torch.cuda.empty_cache()
    audit.update(status="passed", elapsed_seconds=time.monotonic()-started)
    write(audit_path, audit)
    return audit
