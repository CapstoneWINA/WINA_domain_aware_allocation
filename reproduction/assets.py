"""Lock current HF revisions; optionally download Qwen weights on the experiment host."""
import argparse
import datetime
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "reproduction/assets-lock.json"
DATASETS = ["tatsu-lab/alpaca", "piqa", "allenai/ai2_arc", "winogrande",
            "hellaswag", "hails/mmlu_no_train", "gsm8k"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface"))
    from huggingface_hub import HfApi, snapshot_download
    if LOCK.exists():
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
    else:
        api = HfApi()
        info = api.model_info("Qwen/Qwen2.5-7B")
        lock = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "note": "Revisions locked for our run, not author-reported historical revisions.",
                "model": {"id": info.id, "revision": info.sha}, "datasets": {}}
        for path in DATASETS:
            info = api.dataset_info(path)
            lock["datasets"][path] = {"id": info.id, "revision": info.sha}
        LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))
    if args.download_model:
        path = snapshot_download(repo_id=lock["model"]["id"], revision=lock["model"]["revision"],
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
        (ROOT / "reproduction/model-path.txt").write_text(str(Path(path).resolve()) + "\n", encoding="utf-8")
        print(f"MODEL_PATH={path}")


if __name__ == "__main__":
    main()
