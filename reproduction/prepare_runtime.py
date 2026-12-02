"""Create a separate, auditable runtime copy; never edit upstream/wina."""
import argparse
import difflib
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "f31fcc3b27663b2bca066fde7ac1a7e85380d50d"
UPSTREAM = ROOT / "upstream/wina"
RUNTIME = ROOT / "runtime/wina"


def git(*args, cwd=UPSTREAM):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, encoding="utf-8").strip()


def compatible_source(original):
    before, rest = original.split("def _sdpa_forward_qwen(", 1)
    function, after = rest.split("def _sdpa_forward_phi(", 1)
    function = function.replace("self.num_heads", "self.config.num_attention_heads")
    function = function.replace("self.num_key_value_heads", "self.config.num_key_value_heads")
    old = """    kv_seq_len = key_states.shape[-2]
    if past_key_value is not None:
        kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

    query_states, key_states = apply_rotary_pos_emb_qwen2(query_states, key_states, cos, sin, position_ids)
"""
    new = """    # Transformers 4.50 supplies position-indexed RoPE at model level.
    # Calibration calls a decoder layer directly, so construct RoPE there.
    if position_embeddings is None:
        if position_ids is None:
            raise ValueError("Qwen calibration requires position_ids")
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
        rotary_emb = Qwen2RotaryEmbedding(config=self.config, device=value_states.device)
        cos, sin = rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings

    query_states, key_states = apply_rotary_pos_emb_qwen2(query_states, key_states, cos, sin)
"""
    if function.count(old) != 1:
        raise RuntimeError("Unexpected upstream Qwen source; refusing to patch")
    function = function.replace(old, new)
    return before + "def _sdpa_forward_qwen(" + function + "def _sdpa_forward_phi(" + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="https://github.com/microsoft/WINA.git",
                        help="Git repository URL or local offline Git bundle")
    args = parser.parse_args()
    if not UPSTREAM.exists():
        UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", args.source, str(UPSTREAM)], check=True)
        subprocess.run(["git", "checkout", "--detach", COMMIT], cwd=UPSTREAM, check=True)
    if git("rev-parse", "HEAD") != COMMIT or git("diff", "HEAD", "--"):
        raise RuntimeError("upstream/wina must be the clean pinned commit")
    source = UPSTREAM / "wina/self_attn.py"
    raw = source.read_bytes()
    original = raw.decode("utf-8").replace("\r\n", "\n")
    changed = compatible_source(original)
    newline = "\r\n" if b"\r\n" in raw else "\n"
    patched = changed.replace("\n", newline).encode("utf-8")
    if not RUNTIME.exists():
        RUNTIME.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-hardlinks",
                        str(UPSTREAM), str(RUNTIME)], check=True)
        subprocess.run(["git", "checkout", "--detach", COMMIT], cwd=RUNTIME, check=True)
    if git("rev-parse", "HEAD", cwd=RUNTIME) != COMMIT:
        raise RuntimeError("Unexpected runtime commit")
    dirty = set(git("diff", "--name-only", cwd=RUNTIME).splitlines())
    if dirty - {"wina/self_attn.py", "wina/mlp.py"}:
        raise RuntimeError(f"Runtime has unrelated edits: {dirty}")
    target = RUNTIME / "wina/self_attn.py"
    if target.read_bytes() not in (raw, patched, changed.encode("utf-8")):
        raise RuntimeError("Runtime attention contains unrecognized changes")
    target.write_bytes(patched)
    patch = "".join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
                                       fromfile="a/wina/self_attn.py", tofile="b/wina/self_attn.py"))
    mlp_raw = (UPSTREAM / "wina/mlp.py").read_bytes()
    mlp_original = mlp_raw.decode().replace("\r\n", "\n")
    old_mlp = "if hasattr(self, 'config') and self.config.pretraining_tp > 1:"
    if mlp_original.count(old_mlp) != 1:
        raise RuntimeError("Unexpected upstream MLP source")
    mlp_changed = mlp_original.replace(old_mlp, "if getattr(getattr(self, 'config', None), 'pretraining_tp', 1) > 1:")
    mlp_newline = "\r\n" if b"\r\n" in mlp_raw else "\n"
    mlp_patched = mlp_changed.replace("\n", mlp_newline).encode()
    mlp_target = RUNTIME / "wina/mlp.py"
    if mlp_target.read_bytes() not in (mlp_raw, mlp_patched, mlp_changed.encode("utf-8")):
        raise RuntimeError("Unrecognized MLP edits")
    mlp_target.write_bytes(mlp_patched)
    patch += "".join(difflib.unified_diff(mlp_original.splitlines(True), mlp_changed.splitlines(True),
                                        fromfile="a/wina/mlp.py", tofile="b/wina/mlp.py"))
    (ROOT / "reproduction/qwen-transformers-4.50.patch").write_text(patch, encoding="utf-8", newline="\n")
    manifest = {"upstream_commit": COMMIT, "profile": "official-qwen-settings-with-explicit-compatibility-patch",
                "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                "runtime_attention_sha256": hashlib.sha256(patched).hexdigest(),
                "runtime_mlp_sha256": hashlib.sha256(mlp_patched).hexdigest(),
                "algorithm_changes": [], "full_7b_validation": "not yet performed"}
    lock_path = ROOT / "reproduction/source-lock.json"
    if lock_path.exists():
        expected = json.loads(lock_path.read_text(encoding="utf-8"))
        for key in ("upstream_commit", "patch_sha256", "runtime_attention_sha256", "runtime_mlp_sha256"):
            if expected[key] != manifest[key]:
                raise RuntimeError(f"Prepared runtime differs from the published source lock: {key}")
    else:
        lock_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
