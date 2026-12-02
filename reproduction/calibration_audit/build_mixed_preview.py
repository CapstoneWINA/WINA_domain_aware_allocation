"""Build a separate seed-42 mixed preview from unchanged domain-v1 QA records."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / "data/calibration_sets/domain-v1"
DEFAULT_OUTPUT = ROOT / "data/calibration_sets/mixed-v1-preview"
DOMAINS = ("general", "math", "code")
COUNTS = {"general": 14, "math": 13, "code": 13}
TOKENIZER = ROOT / "cache/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796/tokenizer.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def exact_subset(indices, lengths, count, tokens, rng):
    order = list(indices)
    rng.shuffle(order)
    states = [dict() for _ in range(count + 1)]
    states[0][0] = 0
    for index in order:
        for k in range(count, 0, -1):
            for total, mask in list(states[k - 1].items()):
                target = total + lengths[index]
                if target <= tokens and target not in states[k]:
                    states[k][target] = mask | (1 << index)
        if tokens in states[count]:
            mask = states[count][tokens]
            return [i for i in indices if mask & (1 << i)]
    return None


def select_slots(lengths):
    rng = random.Random(42)
    tails = [n - 3 * n // 4 for n in lengths]
    for attempt in range(1, 101):
        math_slots = exact_subset(list(range(40)), lengths, 13, 6000, rng)
        if math_slots is None:
            continue
        remaining = [i for i in range(40) if i not in math_slots]
        code_slots = exact_subset(remaining, lengths, 13, 6000, rng)
        if code_slots is None:
            continue
        general_slots = [i for i in remaining if i not in code_slots]
        slots = {"general": general_slots, "math": math_slots, "code": code_slots}
        totals = [sum(tails[i] for i in slots[d]) for d in DOMAINS]
        if max(totals) - min(totals) <= 1:
            require(all(len(slots[d]) == COUNTS[d] for d in DOMAINS), "Invalid counts")
            require(all(sum(lengths[i] for i in slots[d]) == 6000 for d in DOMAINS), "Invalid budgets")
            return slots, attempt
    raise ValueError("No exact partition within 100 seeded attempts; no constraints relaxed")


def profile(rows):
    dimensions = {}
    for row in rows:
        for key, value in row["dimensions"].items():
            dimensions.setdefault(key, Counter())[str(value)] += 1
    return {
        "examples": len(rows), "tokens": sum(r["n_tokens"] for r in rows),
        "tail_tokens": sum(r["tail_tokens"] for r in rows),
        "answer_touch_tokens": sum(r["answer_touch_tokens"] for r in rows),
        "answer_tokens_in_tail": sum(r["answer_tokens_in_tail"] for r in rows),
        "lengths": [r["n_tokens"] for r in rows],
        "dimensions": {key: dict(value) for key, value in dimensions.items()},
        "audit_flags": dict(Counter(flag for row in rows for flag in row["audit_flags"])),
    }


def fenced(text):
    size = max([3] + [len(m.group()) for m in re.finditer(r"`+", text)]) + 1
    fence = "`" * size
    return f"{fence}text\n{text}\n{fence}\n"


def build_artifacts():
    parent_manifest, parent_policy = load(PARENT / "manifest.json"), load(PARENT / "policy.json")
    require(sha(PARENT / "policy.json") == parent_manifest["policy_sha256"], "Parent policy changed")
    require(sha(TOKENIZER) == parent_policy["tokenizer_sha256"], "Tokenizer changed")
    parent_rows, parent_lines, parent_specs = {}, {}, {}
    for domain in DOMAINS:
        relative = f"{domain}/seed-42/b18000.jsonl"
        path = PARENT / relative
        expected = parent_manifest["files"][relative]
        require(sha(path) == expected["sha256"], f"Parent input changed: {domain}")
        lines = path.read_bytes().splitlines()
        rows = [json.loads(line) for line in lines]
        require(len(rows) == 40 and sum(r["n_tokens"] for r in rows) == 18000, f"Parent shape: {domain}")
        require(all(r["position"] == i and r["domain"] == domain and r["selection_seed"] == 42 for i, r in enumerate(rows)), "Parent labels changed")
        parent_rows[domain], parent_lines[domain] = rows, lines
        parent_specs[domain] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
    lengths = [r["n_tokens"] for r in parent_rows["general"]]
    require(all([r["n_tokens"] for r in parent_rows[d]] == lengths for d in DOMAINS), "Parent length vectors differ")
    slots, attempt = select_slots(lengths)
    assignment = {index: domain for domain in DOMAINS for index in slots[domain]}
    selected = [parent_rows[assignment[i]][i] for i in range(40)]
    # Preserve the exact original JSON line payload; only use a uniform LF delimiter.
    data = b"\n".join(parent_lines[assignment[i]][i] for i in range(40)) + b"\n"
    inherited_keys = ("model", "model_variant", "tokenizer_revision", "tokenizer_sha256", "serialization",
                      "add_special_tokens", "append_eos", "chat_template", "truncation", "padding", "packing",
                      "calibration_batch_size", "input_length_min", "input_length_max", "wina_last_fraction",
                      "question_deduplication_within_selected_set", "dev_split", "token_ids_hash_encoding")
    policy = {key: parent_policy[key] for key in inherited_keys}
    policy.update({
        "version": "mixed-v1-preview", "purpose": "Seed-42 pre-execution input review; no optimality claim",
        "seed": 42, "total_examples": 40, "total_tokens": 18000,
        "domain_examples": COUNTS, "domain_tokens": {d: 6000 for d in DOMAINS},
        "budget_scope": "Whole mixed corpus; each source row's budget_tokens=18000 remains correct for this total",
        "parent_version": "domain-v1", "selection_pool": "Only the three frozen seed-42 b18000 inputs (120 candidate QAs)",
        "selection_algorithm": "Seeded exact-cardinality subset sum: Math 13/6000, Code 13/6000, General remaining 14/6000; first partition with tail-token spread <=1 within 100 attempts",
        "selection_seed": 42, "max_selection_attempts": 100, "max_domain_tail_token_difference": 1,
        "preserve_complete_global_length_vector_and_order": True,
        "content_quota_optimization": False, "benchmark_scores_used_for_selection": False,
        "dev_policy": "Reuse unchanged domain-v1/dev/{domain}.jsonl; never add dev to calibration",
        "planned_domain_mean_weights": {d: {"numerator": 1, "denominator": 3} for d in DOMAINS},
        "objective_implemented": False, "gpu_execution_performed": False,
        "limitation": "Sampling feasibility and input integrity do not prove semantic correctness or best benchmark performance",
    })
    policy_data = json_bytes(policy)
    profiles = {d: profile([r for r in selected if r["domain"] == d]) for d in DOMAINS}
    dev = {d: {"path": f"data/calibration_sets/domain-v1/dev/{d}.jsonl", "sha256": sha(PARENT / f"dev/{d}.jsonl")} for d in DOMAINS}
    manifest = {
        "schema_version": 1, "version": "mixed-v1-preview", "status": "preview_inputs_created",
        "seed": 42, "policy_sha256": hashlib.sha256(policy_data).hexdigest(),
        "parent_manifest": {"path": (PARENT / "manifest.json").relative_to(ROOT).as_posix(), "sha256": sha(PARENT / "manifest.json")},
        "parent_policy": {"path": (PARENT / "policy.json").relative_to(ROOT).as_posix(), "sha256": sha(PARENT / "policy.json")},
        "parent_inputs": parent_specs, "sources": parent_manifest["sources"], "dev_inputs": dev,
        "tokenizer": {"path": TOKENIZER.relative_to(ROOT).as_posix(), "sha256": sha(TOKENIZER), "revision": parent_policy["tokenizer_revision"]},
        "builder": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": sha(__file__)},
        "selection_attempt": attempt, "domain_slot_indices_zero_based": slots,
        "files": {"seed-42/b18000.jsonl": {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), **profile(selected)}},
        "domain_profiles": profiles,
        "samples": [{"position": i, "domain": r["domain"], "sample_id": r["sample_id"], "n_tokens": r["n_tokens"],
                     "parent_path": parent_specs[r["domain"]]["path"], "parent_position": i,
                     "question_sha256": r["question_sha256"], "text_sha256": r["text_sha256"], "input_ids_sha256": r["input_ids_sha256"]}
                    for i, r in enumerate(selected)],
    }
    table = ["| 도메인 | QA | 입력 토큰 | 마지막 25% 토큰 |", "| --- | ---: | ---: | ---: |"]
    table.extend(f"| {d} | {profiles[d]['examples']} | {profiles[d]['tokens']:,} | {profiles[d]['tail_tokens']:,} |" for d in DOMAINS)
    table.append(f"| 합계 | 40 | 18,000 | {sum(p['tail_tokens'] for p in profiles.values()):,} |")
    readme = "\n".join([
        "# Mixed-domain seed 42 사전 확인용 입력", "",
        "General 14개, Math 13개, Code 13개를 각 6,000토큰으로 구성했다. 실제 입력은 `seed-42/b18000.jsonl` 하나다.", "",
        *table, "",
        "## 선택 및 보존 범위", "",
        "- 원본은 정제 No Robots / NuminaMath-1.5 / Magicoder에 연결된 `domain-v1`의 seed 42, b18000 세트다. 전체 후보 풀에서 새로 추출한 것이 아니다.",
        "- 기존 40개 위치마다 세 도메인 중 하나를 선택했다. QA 내용과 JSON 행 payload, token IDs, 원본 position을 그대로 유지했다.",
        "- 전체 40개 입력의 길이 벡터와 순서는 기존 single-domain seed 42 입력과 정확히 같다. 도메인별 길이 분포까지 같다는 뜻은 아니다.",
        "- seed 42로 정확한 개수/토큰 조건을 만족하는 부분집합을 찾고, 도메인별 tail 토큰 차이가 1 이하인 첫 조합을 사용했다. 내용 유형별 최적화나 benchmark 점수 기반 선택은 하지 않았다.",
        "- 입력은 완결된 QA 한 개씩 batch 1로 처리한다. packing, truncation, padding, chat template, 추가 EOS/special token은 없다.",
        "- `budget_tokens=18000`은 전체 혼합 입력의 예산이다. 도메인별 예산/개수는 policy와 manifest에 별도로 기록했다.",
        "- dev는 기존 `domain-v1/dev`를 그대로 참조하며 이 JSONL에 포함하지 않았다.", "",
        "## 확인 파일", "",
        "- `QA_REVIEW.ko.md`: 선택된 40개 질문/답변 원문과 유형을 읽기 쉽게 표시한 검토용 문서.",
        "- `manifest.json`: 선택 ID/순서, 입력 길이, 출처/revision/hash, 유형·언어·잔여 flag 분포.",
        "- `policy.json`: 고정 입력 규칙과 선택 방법.",
        "- `validation.json`: 독립 재토큰화, 원본 대조, 중복/dev 분리, 재현성 확인 결과(검증 명령 완료 후 생성).", "",
        "## 실행 상태와 해석", "",
        "이 입력은 사전 확인용이며 GPU grab/allocate/benchmark는 실행하지 않았다. 기존 domain_calibration runner는 mixed 조건을 아직 지원하지 않으므로 입력 검증 통과가 바로 GPU 실행 준비 완료를 뜻하지 않는다.",
        "후속 mixed mean은 도메인별 평균을 낸 후 1/3씩 반영해야 한다. 40개를 그대로 합산하면 14/13/13 표본 수가 가중치에 영향을 준다. 이 데이터셋 생성 단계는 목적함수를 구현하지 않는다.",
        "원본의 품질 한계는 유지된다. 특히 seed 42 Math에는 proof 유형이 없고, Code는 Python 외 언어도 포함한다. 중복·참조 검사는 의미적 오염 제거와 모든 풀이의 정답성을 보증하지 않는다.", "",
        "## 재생성 및 검증", "",
        "WINA 루트에서 실행하며, 생성기는 이미 존재하는 출력 폴더를 덮어쓰지 않는다.", "",
        "```bash", "python reproduction/calibration_audit/build_mixed_preview.py --output data/calibration_sets/mixed-v1-preview-copy",
        "python reproduction/calibration_audit/verify_mixed_preview.py --directory data/calibration_sets/mixed-v1-preview --check-sources",
        "```", "",
    ])
    review = ["# Mixed-domain seed 42 — 40 QA 원문 검토", "", "실제 입력 순서를 유지했다. 코드·풀이를 실행하거나 수정하지 않았다.", "", *table, ""]
    for i, row in enumerate(selected):
        review.extend([f"## {i+1:02d}. {row['domain']} · {row['n_tokens']} tokens", "",
                       f"- Source ID: `{row['sample_id']}`", f"- 원본/혼합 position: {i}",
                       f"- 유형: `{json.dumps(row['dimensions'], ensure_ascii=False)}`",
                       f"- Audit flags: `{json.dumps(row['audit_flags'], ensure_ascii=False)}`", "",
                       "**Question**", "", fenced(row["question"]), "**Answer**", "", fenced(row["answer"])])
    return {"seed-42/b18000.jsonl": data, "policy.json": policy_data, "manifest.json": json_bytes(manifest),
            "README.ko.md": readme.encode("utf-8"), "QA_REVIEW.ko.md": "\n".join(review).encode("utf-8")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to((ROOT / "data/calibration_sets").resolve()), "Output must stay under data/calibration_sets")
    require(not output.exists(), f"Output already exists; use a new directory: {output}")
    artifacts = build_artifacts()
    output.mkdir(parents=True, exist_ok=False)
    for name, content in artifacts.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    print(f"MIXED_PREVIEW_CREATED {output}")
    print("general=14/6000 math=13/6000 code=13/6000 total=40/18000 seed=42")


if __name__ == "__main__":
    main()
