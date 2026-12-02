"""Run an official script, adding only dataset revision pinning and provenance."""
import argparse
import functools
import json
import os
import runpy
import sys
from pathlib import Path


def install_dataset_pins(lock, log_path):
    import datasets
    original = datasets.load_dataset

    @functools.wraps(original)
    def pinned(path, *args, **kwargs):
        record = lock["datasets"].get(path)
        if record is None:
            raise RuntimeError(f"Unpinned dataset requested: {path}")
        if kwargs.get("revision") not in (None, record["revision"]):
            raise RuntimeError(f"Conflicting dataset revision: {path}")
        kwargs["revision"] = record["revision"]
        result = original(path, *args, **kwargs)
        items = result.items() if isinstance(result, datasets.DatasetDict) else [("selected", result)]
        metadata = {"path": path, "revision": record["revision"],
                    "config": kwargs.get("name", args[0] if args else None),
                    "splits": {name: {"rows": len(data), "fingerprint": data._fingerprint}
                               for name, data in items}}
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metadata) + "\n")
        return result

    datasets.load_dataset = pinned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--dataset-log", type=Path, required=True)
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    repo = args.repo.resolve()
    script = (repo / args.script).resolve()
    if not script.is_relative_to(repo) or not script.is_file():
        raise ValueError("Script must be an existing file inside the pinned runtime")
    lock = json.loads(args.assets.read_text(encoding="utf-8"))
    install_dataset_pins(lock, args.dataset_log)
    sys.path.insert(0, str(repo))
    sys.argv = [str(script), *args.script_args]
    os.chdir(repo)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
