"""Small, offline Qwen integration test; this is NOT a 7B benchmark."""
import argparse
import copy
import contextlib
import json
import os
import platform
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo.resolve()))
    os.environ["USE_TF"] = "0"
    import torch
    import transformers
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from wina.model import Qwen2SparseForCausalLM

    if transformers.__version__ != "4.50.0":
        raise RuntimeError("This compatibility test targets transformers==4.50.0")
    torch.manual_seed(42)
    config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128,
                         attention_dropout=0.0, pad_token_id=0)
    config._attn_implementation = "sdpa"
    dense = Qwen2ForCausalLM(config).eval().to(args.device)
    sparse = Qwen2SparseForCausalLM(copy.deepcopy(config)).eval().to(args.device)
    sparse.load_state_dict(dense.state_dict())
    report = {"python": platform.python_version(), "torch": torch.__version__,
              "transformers": transformers.__version__, "device": args.device,
              "scope": "random tiny Qwen, float32; no 7B weights", "checks": {}}
    temporary_root = Path(__file__).resolve().parent / "checks/tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with contextlib.nullcontext(str(temporary_root / "model")) as folder:
        sparse.build_sparse_layers(folder, False, "wina", "topk", None)
        sparse.set_uniform_sparsity(0)
        tokens = torch.randint(1, 128, (2, 12), device=args.device)
        mask = torch.ones_like(tokens)
        mask[1, :3] = 0
        tokens[1, :3] = 0
        with torch.inference_mode():
            for name, attention_mask in [("prefill", None), ("left_padding", mask)]:
                ref = dense(tokens, attention_mask=attention_mask, use_cache=False).logits
                out = sparse(tokens, attention_mask=attention_mask, use_cache=False).logits
                torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-5)
                report["checks"][name] = {"max_abs_error": (out-ref).abs().max().item()}
            dense_cache = dense(tokens, use_cache=True)
            sparse_cache = sparse(tokens, use_cache=True)
            step = torch.ones((2, 1), dtype=torch.long, device=args.device)
            for index in range(3):
                dense_cache = dense(step, past_key_values=dense_cache.past_key_values, use_cache=True)
                sparse_cache = sparse(step, past_key_values=sparse_cache.past_key_values, use_cache=True)
                torch.testing.assert_close(sparse_cache.logits, dense_cache.logits, atol=2e-6, rtol=2e-5)
                report["checks"][f"decode_{index}"] = {"max_abs_error": (sparse_cache.logits-dense_cache.logits).abs().max().item()}
            # grab_acts/greedyopt call a layer without model-level position_embeddings.
            hidden = dense.model.embed_tokens(tokens)
            positions = torch.arange(12, device=args.device).unsqueeze(0)
            ref = dense.model.layers[0](hidden, position_ids=positions,
                                       position_embeddings=dense.model.rotary_emb(hidden, positions))[0]
            out = sparse.model.layers[0](hidden, position_ids=positions)[0]
            torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-5)
            report["checks"]["standalone_layer"] = {"max_abs_error": (out-ref).abs().max().item()}
            sparse.set_uniform_sparsity(0.5)
            out = sparse(tokens, use_cache=False).logits
            if not torch.isfinite(out).all():
                raise RuntimeError("Nonfinite logits at 50% activation sparsity")
            report["checks"]["sparse_50_percent"] = "finite logits"
    report["status"] = "passed"
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
