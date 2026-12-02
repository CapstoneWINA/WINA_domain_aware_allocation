"""Check published files offline; --prepared also checks runtime and tokenized inputs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reproduction/mixed_calibration"))
from mixed_support import load, require, sha, verify_calculation
from score_dev import dev_inputs
from verify_previous import verify_reference_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", action="store_true",
                        help="Also require the pinned WINA runtime and downloaded tokenizer")
    args = parser.parse_args()
    lock = load(ROOT / "reproduction/mixed_calibration/mixed-lock.json")
    checked, deferred = 0, []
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
    for relative, expected in addon["addon_sources"].items():
        require(sha(ROOT / relative, normalized=True) == expected, f"Changed domain source: {relative}")
    require(sha(ROOT / "data/calibration_sets/domain-v1/manifest.json") == addon["corpus_manifest_sha256"],
            "Domain corpus manifest changed")
    verify_calculation()
    for version in ("v1", "v2", "unified", "worst", "coeff", "normalized"):
        verify_reference_sources(version, check_shared=False)
    for name in ("domain-v1", "mixed-v1-preview"):
        directory = ROOT / "data/calibration_sets" / name
        manifest = load(directory / "manifest.json")
        for relative, spec in manifest["files"].items():
            require(sha(directory / relative) == spec["sha256"], f"Changed frozen input: {name}/{relative}")
    dev, _ = dev_inputs()
    sources = list((ROOT / "reproduction").rglob("*.py"))
    for path in sources:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    if args.prepared:
        from support import verify_addon
        from mixed_support import inputs, verify_sources
        from verify_calibration_inputs import verify
        verify_addon()
        verify_sources()
        tokenizer = next(ROOT / p for p in lock["files"]["raw"] if p.endswith("/tokenizer.json"))
        verify(ROOT / "data/calibration_sets/domain-v1", tokenizer, check_sources=False)
        inputs()
    print(json.dumps({"status": "passed", "checked_locked_files": checked,
                      "python_files_parsed": len(sources), "held_out_qa": len(dev),
                      "prepared_runtime_and_tokenization_checked": args.prepared,
                      "deferred_runtime_and_cache_files": len(deferred),
                      "gpu_execution_checked": False}, indent=2))


if __name__ == "__main__":
    main()
