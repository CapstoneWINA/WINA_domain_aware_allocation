# WINA Domain-Aware Allocation

[원본 WINA 논문](https://arxiv.org/abs/2505.19427) · [Microsoft WINA 구현](https://github.com/microsoft/WINA) · [혼합 calibration 입력](data/calibration_sets/mixed/seed-42/b18000.jsonl)

같은 비율의 activation을 0으로 만들어도, 어느 레이어의 어느 projection에 희소성을 더 배분하느냐에 따라 모델의 답이 달라집니다. 이 프로젝트는 **일반·수학·코드 도메인의 레이어 출력 오차를 따로 측정해 WINA의 sparsity 배분표를 선택**합니다. Qwen2.5-7B Base에서 calibration 도메인과 배분 기준을 바꿔 가며, 그 선택이 일반 벤치마크 6종과 코드 생성 성능에 미치는 영향을 평가했습니다.

**바로가기** · [대표 결과](#대표-결과) · [재현 절차](#재현-절차) · [방법](#방법)

## 대표 결과

Qwen2.5-7B Base에서 sparsity **25%, 40%, 50%, 65%**에 같은 가중치를 주어 구한 평균입니다. 일반 6종은 PIQA, ARC-Challenge, WinoGrande, HellaSwag, MMLU, GSM8K의 점수를 동일하게 평균했습니다. HumanEval(HE)과 HumanEval+(HE+)는 각각 164문제의 pass@1입니다.

| 배분 방법 | 일반 6종 평균 (%) | HE (%) | HE+ (%) |
| --- | ---: | ---: | ---: |
| WINA 기준선 (재현) | 68.378 | **48.93** | 42.68 |
| Mixed Mean | 68.419 | 45.27 | 39.48 |
| Mixed Worst | 68.597 | 48.02 | **42.99** |
| Mean-Max (λ = 0.5) | **68.764** | 46.49 | 41.31 |

Mean-Max는 일반 6종에서 WINA보다 평균 **0.386%p** 높았고, HE와 HE+에서는 각각 2.44%p, 1.37%p 낮았습니다. Mixed Worst는 HE+에서 WINA보다 0.30%p 높았습니다.

## 재현 절차

아래 예제는 대표 결과표의 **Mean-Max (λ = 0.5)** 한 행을 재현합니다. seed 42의 QA 40개와 토큰 ID는 `data/calibration_sets/mixed/`에 들어 있습니다. 한 번 만든 배분표로 sparsity 25%, 40%, 50%, 65%를 모두 평가합니다.

### 1. 저장소와 환경 준비

```bash
git clone https://github.com/CapstoneWINA/WINA_domain_aware_allocation.git
cd WINA_domain_aware_allocation
```

**GPU 없이 입력 확인.** 저장소 루트에서 아래 명령을 실행하면 mixed QA 40개, 총 18,000토큰, 도메인별 6,000토큰을 확인할 수 있습니다. Python 3.11만 있으면 됩니다.

```bash
python3.11 reproduction/validate_setup.py
```

**7B 실험 환경.** Linux x86_64, Python 3.11과 venv, Git, C/C++ 빌드 도구, CUDA Toolkit 12.1이 필요합니다. GPU 사전 검사는 NVIDIA Ampere 이상과 VRAM 23 GiB 이상을 요구합니다. 전체 실험에 사용한 장비는 A100 80GB 한 장입니다. CUDA를 별도 위치에 설치했다면 먼저 `CUDA_HOME`을 지정하세요.

```bash
bash reproduction/setup.sh &&
source reproduction/env.sh &&
.venv/bin/python reproduction/assets.py --download-model
```

설치 스크립트가 PyTorch 2.4.0/cu121, Transformers 4.50.0, FlashAttention 2.6.1을 설치하고 WINA에 Qwen 호환 패치를 적용합니다. 이후 명령은 저장소 루트의 같은 Bash 셸에서 실행합니다.

### 2. 방법 선택과 배분표 생성

`ARGS`에서 방법을 한 번 선택하면 `check`, `grab`, `allocate`, `eval`이 같은 조건을 사용합니다. `check` 출력의 `run_dir`이 해당 실험의 저장 폴더입니다.

| 방법 | `ARGS` | 자동 저장 폴더 |
| --- | --- | --- |
| Mixed Mean | `--objective mean` | `runs/mixed/mean/` |
| Mixed Worst | `--objective worst` | `runs/mixed/worst/` |
| Mean-Max (λ = 0.5) | `--objective mean_max --coefficient 0.5` | `runs/mixed/mean_max/c-0.5/` |
| Mean-Std (β = 0.5) | `--objective mean_std --coefficient 0.5` | `runs/mixed/mean_std/c-0.5/` |
| Normalized Mean-Max (λ = 0.5) | `--objective mean_max_normalized --coefficient 0.5` | `runs/mixed/mean_max_normalized/c-0.5/` |

```bash
PY=.venv/bin/python
MIXED=reproduction/mixed/run.py
ARGS=(--objective mean_max --coefficient 0.5)
SPARSITIES=(0.25 0.4 0.5 0.65)

"$PY" "$MIXED" check "${ARGS[@]}" &&
"$PY" "$MIXED" grab "${ARGS[@]}" --execute &&
"$PY" "$MIXED" allocate "${ARGS[@]}" --execute
```

- **`check`**는 고정 입력의 토큰 ID, 모델, 실행 환경을 확인합니다.
- **`grab`**은 QA를 모델에 통과시켜 각 레이어의 입력 activation과 histogram을 저장합니다.
- **`allocate`**는 저장한 activation으로 projection 후보를 비교해 28개 레이어의 배분표를 만듭니다. 첫 번째 레이어의 표는 실험 폴더의 `outputs/wina/Qwen-2.5-7B/lookup/layer-0/results.csv`에 저장됩니다.

`grab`, `allocate`, `eval`은 `--execute`를 붙여야 계산을 시작합니다. 배분표가 완성된 조건은 다음 평가 단계부터 실행할 수 있습니다.

### 3. 일반 벤치마크 6종

```bash
(
  set -e
  for s in "${SPARSITIES[@]}"; do
    "$PY" "$MIXED" eval "${ARGS[@]}" --sparsity "$s" --execute
  done
)
```

sparsity마다 PIQA, ARC-Challenge, WinoGrande, HellaSwag, MMLU, GSM8K를 평가합니다. 예를 들어 50%의 완료 상태는 실험 폴더의 `records/eval-0.5.json`에서, 여섯 과제의 점수는 `records/eval-0.5-*.harness.json`에서 확인할 수 있습니다.

### 4. HumanEval / HumanEval+

`RUN`에 2단계에서 확인한 `run_dir`을 넣습니다. 아래 값은 Mean-Max (λ = 0.5)의 기본 경로입니다. 각 sparsity에서 GPU로 164개 답안을 한 번 생성하고, 같은 답안을 Docker의 Linux 컨테이너에서 채점해 HE와 HE+의 pass@1을 함께 구합니다.

```bash
RUN=runs/mixed/mean_max/c-0.5
H=reproduction/humaneval
DATA=cache/humanevalplus-v0.1.10
HE="$RUN/humaneval"

(
  set -e
  "$PY" "$H/prepare.py" data --data "$DATA"
  for s in "${SPARSITIES[@]}"; do
    "$PY" "$H/generate.py" --sparsity "$s" --allocation-run "$RUN" --data "$DATA" --run "$HE"
  done
  "$PY" "$H/scorer/score_docker.py" build
  "$PY" "$H/scorer/score_docker.py" score --case all --data "$DATA" --run "$HE" --scores "$HE/scores"
)
```

**최종 점수표**는 `$HE/scores/comparison.md`와 `$HE/scores/comparison.csv`입니다. 대표 결과표의 한 행을 계산할 때는 네 sparsity의 점수를 같은 가중치로 평균합니다.

### 선택 사항

**Dev 오차 측정.** 계수를 비교하려면 배분표 생성 후 `RUN`을 해당 실험 폴더로 설정하고 아래 명령을 실행하세요. 고정 dev QA 60개(도메인당 20개)에서 네 sparsity의 레이어 출력 오차를 측정합니다. 출력의 `DEV_REPORT`가 결과 JSON의 경로입니다. [Dev 평가 코드](reproduction/mixed/score_dev.py)

```bash
"$PY" reproduction/mixed/score_dev.py score --run-dir "$RUN" --execute
```

**배포 파일 대조.** 모델과 런타임을 준비한 뒤 `.venv/bin/python reproduction/validate_setup.py --prepared --release`를 실행하면 고정 입력을 재토큰화하고 배포 파일 체크섬을 대조합니다.

**다른 calibration 조건.** Single-domain은 `--domain general`, `--domain math`, `--domain code`로 선택합니다. Dense와 WINA 기준선은 별도 진입점을 사용합니다. [Single-domain 실행 코드](reproduction/domain_calibration/run.py) · [기준선 실행 코드](reproduction/run.py)

## 방법

WINA는 토큰마다 activation의 크기와 가중치 행렬의 열별 L2 norm을 이용해 보존할 성분을 고릅니다. 배분표는 각 레이어의 `q`, `k`, `v`, `o`, `gate`, `up`, `down` projection에서 얼마만큼의 성분을 0으로 만들지 정합니다. 이 프로젝트는 WINA의 마스킹 방식을 사용하고, 배분표를 만드는 greedy 탐색의 **후보 선택 기준**을 바꿉니다.

한 단계에서 projection 하나의 sparsity를 올려 보고, 각 QA에 대해 원래 레이어 출력과 후보를 적용한 레이어 출력 사이의 오차를 구합니다. 그 오차를 같은 도메인의 QA끼리 평균한 값이 $E_G, E_M, E_C$입니다. 아래 기준으로 후보마다 점수를 계산해 가장 낮은 후보를 선택하고 다음 단계로 넘어갑니다.

| 배분 기준 | 후보 점수 |
| --- | --- |
| Mixed Mean (`mean`) | 세 도메인 오차의 평균 $\mu=(E_G+E_M+E_C)/3$ |
| Mixed Worst (`worst`) | 세 도메인 오차 중 최댓값 $M=\max(E_G,E_M,E_C)$ |
| Mean-Max (`mean_max`) | $\mu+\lambda M$ |
| Mean-Std (`mean_std`) | $\mu+\beta\sigma$, 여기서 $\sigma$는 세 도메인 오차의 모집단 표준편차 |
| Normalized Mean-Max (`mean_max_normalized`) | $\mu+\lambda\bar{s}\max_{d:s_d>0}(E_d/s_d)$ |

정규화 버전에서 $s_d$는 **현재 단계에서 시도한 후보들**의 도메인 $d$ 오차 평균이고, $\bar{s}$는 세 $s_d$의 평균입니다. 모든 $s_d$가 0이면 벌점도 0입니다. 평균 항은 그대로 두고, 최대오차 항에서 각 도메인의 오차를 해당 도메인의 후보 평균과 비교합니다. [목적함수 구현](reproduction/mixed/weighted_objective.py)

| Calibration 조건 | 입력 |
| --- | --- |
| WINA 기준선 | Alpaca 20개 |
| Single-domain | General(No Robots), Math(NuminaMath-1.5), Code(Magicoder) 각각 별도 실험. 조건당 QA 40개, 18,000토큰 |
| Mixed-domain | General 14개, Math 13개, Code 13개. 도메인당 6,000토큰, 총 18,000토큰 |

Single/Mixed 주 실험은 seed 42의 고정 입력을 사용합니다. 모든 mixed 방법이 같은 40개 QA를 공유하므로, 목적함수에 따른 차이를 같은 입력에서 비교할 수 있습니다.

## 기반 코드와 데이터

기반 코드는 [Microsoft WINA](https://github.com/microsoft/WINA)의 commit `f31fcc3b27663b2bca066fde7ac1a7e85380d50d`입니다. 원본 WINA의 activation reconstruction·greedy allocation과 본 프로젝트의 도메인별 목적함수 변경을 구분하며, Qwen 호환 변경은 `reproduction/qwen-transformers-4.50.patch`에 보관합니다.

모델과 벤치마크의 revision은 [assets-lock.json](reproduction/assets-lock.json)에, No Robots, NuminaMath-1.5, Magicoder의 출처와 revision은 [데이터 manifest](data/calibration_sets/domain-v1/manifest.json)에 기록했습니다. HE/HE+ 채점기는 EvalPlus 0.3.1에 `find_zero` 테스트를 통과했을 때 성공으로 기록되도록 수정했습니다. 기반 코드·모델·데이터·평가 도구의 이용 조건은 각 원본 프로젝트를 따릅니다.
