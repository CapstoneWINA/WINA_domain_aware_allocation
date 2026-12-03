"""Check the published calibration inputs offline, with optional release and runtime checks."""
import argparse
import ast
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reproduction/mixed"))
from mixed_support import inputs, load, require, sha
from score_dev import dev_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", action="store_true",
                        help="Also require the pinned WINA runtime and downloaded tokenizer")
    parser.add_argument("--release", action="store_true", help="Also compare files with the published source snapshot")
    args = parser.parse_args()
    checked, deferred = 0, []
    if args.release:
        lock = load(ROOT / "reproduction/release-files.json")
        for mode, entries in lock["files"].items():
            for relative, expected in entries.items():
                if not args.prepared and relative.startswith(("runtime/", "cache/")):
                    deferred.append(relative)
                    continue
                path = (ROOT / relative).resolve()
                require(path.is_relative_to(ROOT) and path.is_file(), f"Missing/outside file: {relative}")
                require(sha(path, normalized=mode == "text_lf") == expected, f"Changed file: {relative}")
                checked += 1
    addon = load(ROOT / "reproduction/domain_calibration/addon-lock.json")
    require(sha(ROOT / "data/calibration_sets/domain-v1/manifest.json") == addon["corpus_manifest_sha256"],
            "Domain corpus manifest changed")
    for name in ("domain-v1", "mixed"):
        directory = ROOT / "data/calibration_sets" / name
        manifest = load(directory / "manifest.json")
        for relative, spec in manifest["files"].items():
            require(sha(directory / relative) == spec["sha256"], f"Changed frozen input: {name}/{relative}")
    _, mixed_input = inputs()
    dev, _ = dev_inputs()
    sources = list((ROOT / "reproduction").rglob("*.py"))
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if args.prepared:
        from support import verify_addon
        from verify_mixed import verify as verify_mixed
        from verify_calibration_inputs import verify
        verify_addon()
        mixed = ROOT / "data/calibration_sets/mixed"
        tokenizer = ROOT / load(mixed / "manifest.json")["tokenizer"]["path"]
        verify(ROOT / "data/calibration_sets/domain-v1", tokenizer, check_sources=False)
        verify_mixed(mixed)
    print(json.dumps({"status": "passed", "release_files_checked": checked,
                      "python_files_parsed": len(sources), "mixed_input": mixed_input, "held_out_qa": len(dev),
                      "prepared_runtime_and_tokenization_checked": args.prepared,
                      "deferred_runtime_and_cache_files": len(deferred),
                      "gpu_execution_checked": False}, indent=2))


if __name__ == "__main__":
    main()
