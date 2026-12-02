# WINA Domain-Aware Allocation

WINA의 layer별 sparsity allocation을 calibration 도메인별 reconstruction error로 선택하는 실험 코드입니다. Qwen2.5-7B Base에서 single-domain, mixed-mean, mixed-worst, mean-max, mean-std 및 정규화한 mean-max를 비교합니다.

## 구성

```text
WINA_domain_aware_allocation/
├── README.md
├── .gitignore
├── .gitattributes
├── reproduction/
│   ├── setup.sh / env.sh          # 일반 Linux/CUDA 환경 설치·설정
│   ├── requirements.txt          # 패키지 버전
│   ├── assets.py / assets-lock.json
│   ├── prepare_runtime.py / source-lock.json
│   ├── qwen-transformers-4.50.patch
│   ├── preflight.py / smoke_qwen.py / validate_setup.py
│   ├── run.py / pinned_entrypoint.py / check_data.py
│   ├── calibration_audit/         # 고정 입력 검증·mixed 구성
│   ├── domain_calibration/        # single-domain 실행
│   ├── mixed_calibration/         # mixed 목적함수·실행·dev·테스트
│   │   └── reference/             # 이전 계산 비교용 최소 소스·체크섬
│   └── humaneval/                 # HE/HE+ 답 생성·내보내기
│       └── scorer/                # Docker 채점
└── data/calibration_sets/
    ├── domain-v1/                 # single-domain calibration 및 dev
    └── mixed-v1-preview/          # 사용한 mixed 입력 40 QA / 18,000 tokens
```

`upstream/`, `runtime/`, `cache/`, `runs/`, `.venv/`는 설치·실행 시 생성되며 Git에서 제외됩니다. 중간 tensor, 실행 로그, raw 평가 JSON, allocation 산출물, 이전 전송 ZIP은 공개 파일 목록에 포함하지 않습니다.

## 시작하기

Linux x86_64, NVIDIA GPU, Python 3.11, CUDA Toolkit 12.1 환경에서 저장소 루트로 이동한 뒤 실행합니다.

```bash
bash reproduction/setup.sh
source reproduction/env.sh
PY=.venv/bin/python
"$PY" reproduction/assets.py --download-model
"$PY" reproduction/validate_setup.py --prepared
```

Git, Python 3.11의 venv, C/C++ build tools 및 NVIDIA driver가 필요합니다. `nvidia-smi`와 `nvcc --version`이 동작해야 하며, CUDA 설치 경로가 기본 경로와 다르면 `CUDA_HOME`을 지정합니다. PyTorch 2.4.0/cu121, Transformers 4.50.0, FlashAttention 2.6.1을 포함한 패키지 버전을 고정합니다. RunPod 전용 경로와 전용 runner는 사용하지 않습니다.

```bash
# 예: mixed-worst
"$PY" reproduction/mixed_calibration/run.py check --objective worst
"$PY" reproduction/mixed_calibration/run.py grab --objective worst --execute
"$PY" reproduction/mixed_calibration/run.py allocate --objective worst --execute
"$PY" reproduction/mixed_calibration/run.py eval --objective worst --sparsity 0.5 --execute
```

`grab`, `allocate`, `eval`은 `--execute`를 붙여야 계산합니다. `all` 단계는 없습니다. Dev 측정은 선택 사항이며 benchmark의 필수 선행 단계가 아닙니다.

## 검증과 실험 조건

GPU 없이 공개 파일·입력 해시와 수식 보존을 확인하려면 `python reproduction/validate_setup.py`를 실행합니다. `--prepared`는 설치된 runtime과 tokenizer를 이용한 검증을 추가합니다. 이 검사는 실제 GPU benchmark를 실행하지 않습니다.

Mixed calibration은 seed 42, General/Math/Code 각 6,000 tokens, 총 40 QA(14/13/13)와 18,000 tokens를 사용합니다. Dev는 별도로 고정한 도메인별 20 QA, 총 60 QA입니다. Benchmark sparsity는 0.25/0.40/0.50/0.65입니다. `mean_max`, `mean_std`, `mean_max_normalized`는 `--coefficient`로 각각 λ, β, λ를 지정합니다. 지원 옵션은 각 runner의 `--help`에서 확인할 수 있습니다.

상세 방법론·실험 절차·결과표는 별도 manual report로 관리합니다. GitHub에는 최상위 README 외의 Markdown 문서를 포함하지 않습니다.

모델·입력·실행 조건을 식별하는 lock 파일과 해시 검사를 유지합니다. 계산 코드를 수정한 새 실험은 별도 구현 버전과 새 run으로 관리해야 합니다. 기존 run의 기록을 수정해서 새로운 방법의 결과로 재사용하면 안 됩니다.

기반 WINA 소스는 고정 commit으로 설치 시 가져오며, 현재 코드는 그 위에 Qwen/Transformers 호환 patch를 적용합니다. 일반 benchmark evaluator가 공유되므로 `reproduction/run.py`는 domain 실험에도 필요합니다. WINA baseline 실험을 먼저 완료할 필요는 없습니다.

이 저장소의 결과 범위는 reconstruction error와 task 성능입니다. 전용 sparse kernel을 통한 속도·메모리 효율 검증은 이 공개 실험 범위에 포함하지 않습니다.

## 기반 코드와 데이터

기반 코드는 [Microsoft WINA](https://github.com/microsoft/WINA)의 commit `f31fcc3b27663b2bca066fde7ac1a7e85380d50d`입니다. 원본 WINA의 activation reconstruction·greedy allocation과 본 프로젝트의 도메인별 목적함수 변경을 구분하며, Qwen 호환 변경은 `reproduction/qwen-transformers-4.50.patch`에 보관합니다.

모델은 `Qwen/Qwen2.5-7B`이며 모델·benchmark dataset revision은 `reproduction/assets-lock.json`에 기록합니다. Calibration 입력은 No Robots, NuminaMath-1.5, Magicoder에서 가져왔으며 정확한 repository와 revision은 `data/calibration_sets/domain-v1/manifest.json`의 `sources`에 있습니다. HE/HE+ 채점은 EvalPlus 0.3.1을 사용하고, 기존 find_zero oracle 수정과 테스트를 scorer에 유지합니다. 기반 코드·모델·데이터·평가 도구의 이용 조건은 각 원본 프로젝트의 조건을 따릅니다.
