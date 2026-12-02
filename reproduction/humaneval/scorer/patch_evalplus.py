"""Backport EvalPlus PR #241 to the pinned 0.3.1 image during Docker build."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

PATCH_ID = "evalplus-0.3.1-find-zero-bookkeeping-pr241"
UPSTREAM_COMMIT = "6eb1e199c2e370518e7bf3e8eee6322c2b23c89c"
BEFORE = (
    '                        if "find_zero" == entry_point:\n'
    '                            assert abs(_poly(*inp, out)) <= atol\n'
    '                            continue\n'
)
AFTER = BEFORE.replace(
    '                            continue\n',
    '                            details[i] = True\n'
    '                            progress.value += 1\n'
    '                            continue\n',
)


def main():
    distribution = importlib.metadata.distribution("evalplus")
    if distribution.version != "0.3.1":
        raise RuntimeError("Backport expects exactly EvalPlus 0.3.1")
    target = Path(distribution.locate_file("evalplus/eval/__init__.py"))
    original = target.read_bytes()
    source = original.decode("utf-8")
    newline = "\r\n" if "\r\n" in source else "\n"
    before = BEFORE.replace("\n", newline)
    after = AFTER.replace("\n", newline)
    if source.count(before) != 1 or after in source:
        raise RuntimeError("Unexpected oracle source; refusing an ambiguous patch")
    patched = source.replace(before, after, 1).encode("utf-8")
    compile(patched, str(target), "exec")
    target.write_bytes(patched)
    provenance = {
        "package": "evalplus", "version": distribution.version,
        "patch_id": PATCH_ID, "upstream_commit": UPSTREAM_COMMIT,
        "upstream_pr": "https://github.com/evalplus/evalplus/pull/241",
        "scope": "Record successful find_zero tests before continue; oracle assertion unchanged",
        "source_before_sha256": hashlib.sha256(original).hexdigest(),
        "source_after_sha256": hashlib.sha256(patched).hexdigest(),
    }
    Path("/opt/scorer-patches.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"EVALPLUS_PATCH_APPLIED {PATCH_ID}", flush=True)


if __name__ == "__main__":
    main()
