# qwen4-35b-a3b-ko-langfix

**English summary.** Qwen4-35B-A3B sometimes drops Chinese characters (and stray foreign words) into Korean answers,
especially in long agent conversations. This repo extracts the single *Korean* component (c19) from
[LPFchan's Multilingual-Fix LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (rank 37, `lm_head` only)
into a 0.5 MB rank-1 PEFT adapter, and merges it into the MLX 4-bit model by rewriting only the shard that holds `lm_head`.
In a re-test on one M1 Max, answers containing Chinese characters fell from 15/24 to 0/24 (Korean prompts) and 3/4 to 0/4
(replayed real agent conversation), with no measurable speed loss under speculative decoding — the full 37-component
LoRA cost 6–10% on coding and agent chats. Small samples (2–4 runs per prompt); see limitations.

---

Qwen4-35B-A3B를 한국어로 쓰면 답에 한자(중국어)가 섞이는 문제를, 출력층 LoRA의 **한국어 성분 하나만** 골라 가중치에 합쳐서 줄입니다.
MLX 4bit 모델 기준으로 7개 shard 중 `lm_head`가 든 1개(약 1GB)만 새로 쓰고, 나머지는 원본을 링크합니다.

**빠른 설치** (Apple Silicon Mac, 원본 `mlx-community/Qwen4-35B-A3B-4bit`가 `~/models`에 있을 때). 자세한 안내와 AI 코딩 도구용 프롬프트는 **[INSTALL.md](INSTALL.md)**.

```sh
git clone https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix.git && cd qwen4-35b-a3b-ko-langfix
python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/merge_mlx.py ~/models/Qwen4-35B-A3B-4bit adapter ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
```

## 문제

로컬 Qwen4를 에이전트(Hermes)에 붙여 한국어로 쓰면, 문맥이 길어질수록 이런 답이 나옵니다.

- "上面的 답이And if you meant…另론别的话题"
- "사회초년생이 먼저**直面**하는 현실", "데이터를 끌어오는**时间里**이 과정이", "**上周** 대비"
- "**指正**해 주신", "**覆盖面**이", "**指正** recebida" (재시험의 실제 대화 재생에서)
- 영어·기타 언어 단어: "stabil하게", "abaixo 7가지", "kadar"

시스템 프롬프트("한국어로만 답한다"), 샘플링 조정(Qwen 권장값)으로는 조금 줄 뿐 사라지지 않았고, `min_p 0.1`은 긴 문맥에서 반복 루프를 일으켰습니다.
사용한 서버(Splash)는 LoRA 붙이기와 `logit_bias`를 지원하지 않아 **가중치에 미리 합치는** 방식을 택했습니다.

## 핵심 결과 (재시험)

세 버전 모두 같은 서버 옵션(문맥 300K, 생각 예산 8192, 추론 low, 같은 추측 디코딩 보조 모델), max_tokens 3000.

| | 원본 | 전체 보정 v2 (37성분) | **ko-only v2 (c19)** |
|---|---|---|---|
| 한국어 답 중 한자 섞인 답 (24개) | **15개** (139자: 量和, 摄入, 心悸, 上限…) | 0 | **0** (괄호 한자 병기만 2개: 성(城), 수군(水軍)) |
| 생각 속 한자 | 702자 (24개 중 17개) | 151자 (7개) | 40자 (4개) |
| Hermes 대화 재생 27K 지점 (4개) | **3개** | 0 | **0** |
| Hermes 대화 재생 50K 지점 (4개) | 0 | 0 | 0 |
| 코딩 답 속 한자 (8개) | 2개 ("디렉터리树下", "写法") | 0 | **0** |
| 한국어 답 속 영어 단어 (답당 평균) | 4.2 | 4.1 | 2.6 |
| 속도 한국어 (tok/s) | 64.7 | 67.0 (+4.6% ±9.8) | 64.3 (**-0.3% ±4.7**) |
| 속도 코딩 | 89.4 | 82.6 (-7.3% ±9.2) | 92.1 (**+3.2% ±5.7**) |
| 속도 Hermes 재생 27K / 50K | 66.5 / 73.0 | 62.5 / 66.0 (-5.9% / -9.6%) | 64.9 / 70.8 (-2.4% / -3.0%) |

± 는 질문별 속도 변화의 대략 95% 범위. 속도는 Splash 로그(M1 Max 64GB) 기준.

![한자 섞인 답 비율](figures/hanja_rate.png)

![버전·작업별 속도](figures/speed.png)

## 작동 원리

원본 LoRA(LPFchan, v3.2)는 학습 없이 만든 rank 37 어댑터입니다. 저자 설명에 따르면 모델의 마지막 은닉 상태에 Ridge 회귀로
**언어 감지 벡터**(`lora_A`의 행) 37개를 풀고, 각 감지기에 **토큰 마스크**(`lora_B`의 열)를 짝지어 "지금 쓰는 언어가 아닌 문자"의 logit을 낮춥니다.

```mermaid
flowchart LR
    h["마지막 은닉 상태 h<br/>(2048)"] --> W["원래 lm_head W"]
    h --> A["감지기 A₁₉ · h<br/>'지금 한국어를 쓰는 중인가?'<br/>(스칼라)"]
    A --> B["마스크 B₁₉<br/>한자 −4.81 · 기타 문자 −3.59<br/>라틴 −1.80 / −0.80 · 한글 0"]
    W --> S(("+"))
    B --> S
    S --> L["logit<br/>한국어 문맥일 때만<br/>한자·외국 문자 확률 ↓"]
```

37개 성분을 문자 종류별로 보면 각 성분이 어느 언어용인지 드러납니다. 흰 칸이 그 성분이 **누르지 않는** 문자입니다.
c19는 한글만 빼고 모두 누르는 **한국어 성분**, c15는 일본어(가나), c35는 번체 중국어, c31은 태국어, c03·c08은 키릴 문자권 등입니다.
c36은 거의 아무것도 누르지 않고 라틴 토큰 4%만 누르는 "비영어 문맥 속 영어 단어 억제" 성분입니다.

<img src="figures/components_heatmap.png" width="560" alt="37성분 × 문자 억제 히트맵">

c19 마스크는 0 이하 몇 단계 값입니다. 한자는 가장 강하게(-4.81), 라틴 조각은 약하게 누르고, 한글 토큰 등 33,596개는 0(손대지 않음)입니다.

![c19 마스크 단계](figures/c19_levels.png)

### 왜 성분을 골라야 하나 — 추측 디코딩

로컬 서버는 작은 보조 모델이 다음 토큰 여러 개를 짐작하고 본체가 한 번에 확인하는 **추측 디코딩**으로 속도를 냅니다.
속도는 "한 번에 통과한 토큰 수"에 거의 비례합니다(통과 1토큰당 약 25 tok/s). 보조 모델은 **원본** 본체의 출력에 맞춰 학습됐으므로,
본체 출력을 바꾸면 그만큼 짐작이 빗나가 느려집니다.

```mermaid
flowchart TB
    D["보조 모델(원본에 맞춰 학습)<br/>다음 토큰 k개 짐작"] --> V{"본체가 한 번에 확인"}
    V -- "일치" --> OK["k개 통과 → 빠름"]
    V -- "불일치" --> NG["앞부분만 통과 → 느림"]
    F["전체 37성분<br/>(가설) 다른 언어 감지기 36개가<br/>한국어·코드 문맥에서도 조금씩 반응하는 것으로 보임"] -. "출력 변화 큼(추정)" .-> V
    K["c19만<br/>한국어 문맥에서 한자·외국 문자만 누름<br/>(4bit 재양자화로 라틴 억제는 약해짐)"] -. "출력 변화 작음(추정)" .-> V
```

한국어만 쓴다면 c19 하나로 한자 섞임이 사라졌고(위 표), c19만 합친 판에서는 코딩·에이전트 대화의 속도 손해가 보이지 않았습니다.
이는 다른 언어 감지기 36개가 한국어·코드 문맥에서도 조금씩 반응해 짐작을 빗나가게 하기 때문으로 보입니다(가설).
다만 ko-only는 4bit 재양자화로 c19의 라틴 억제도 약해졌기 때문에(아래 독립 검증), 속도 회복의 원인이 "성분 제거"인지 "라틴 억제 약화"인지는 구분하지 못했습니다.

## 사용법

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# MLX 4bit 모델 + 이 저장소의 어댑터 → 새 모델 폴더 (원본은 건드리지 않음)
python scripts/merge_mlx.py ~/models/Qwen4-35B-A3B-4bit adapter ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
# 링크 대신 파일을 복사하려면 --copy (약 31GB)
```

- 원본 모델은 `mlx-community/Qwen4-35B-A3B-4bit`(affine 4bit, group 64)로 시험했습니다. 스크립트는 `config.json`의 `quantization`과
  `model.safetensors.index.json`에서 `lm_head`가 든 shard를 찾아 그 파일만 새로 씁니다. 나머지 파일은 원본으로의 심볼릭 링크라 추가 용량은 약 1GB입니다.
- **Splash (1.8.0-m1, 시험함)**: 모델 경로를 새 폴더로 바꾸면 됩니다. 추측 디코딩 보조 모델(DFlash2 등)은 원본용 그대로 씁니다.
- **mlx-lm·LM Studio 등 (시험 안 함)**: 원본과 같은 형식이라 `mlx_lm.server --model ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only` 처럼 원본 대신 새 폴더를 지정하면 될 것입니다.
- 단계별 안내, 결과 확인(SHA-256), 되돌리기, 자주 묻는 것은 [INSTALL.md](INSTALL.md)에 있습니다.
- 원본 LoRA 전체(37성분)를 합치려면 어댑터 자리에 원본 `peft/` 폴더를 넣으면 됩니다(전체 보정 v2와 같은 결과).
- 다른 성분 조합: `scripts/extract_adapter.py <원본 peft 폴더> <출력> --components 19 36`

### 합치는 원리 (병합 방식 v2)

**safetensors 파일은 "이름 붙은 텐서(숫자 배열)"의 모음**입니다. 원본 모델은 7개 파일(shard)로 나뉘어 있고,
어떤 이름이 어느 파일에 있는지는 `model.safetensors.index.json`에 적혀 있습니다. 출력층 `lm_head`는 7번 shard에 있고,
이 파일에는 텐서가 289개 들어 있습니다. 4bit 양자화 때문에 `lm_head` 하나가 텐서 세 개로 저장됩니다.

| 텐서 이름 | 모양 | 형식 | 뜻 |
|---|---|---|---|
| `lm_head.weight` | 248,320 × 256 | uint32 | 4bit 정수(0~15) 8개씩 한 칸에 묶음. 256 × 8 = 2,048 = 은닉 차원 |
| `lm_head.scales` | 248,320 × 32 | bf16 | 64개 묶음(group)마다 배율 하나. 2,048 ÷ 64 = 32 |
| `lm_head.biases` | 248,320 × 32 | bf16 | 64개 묶음마다 기준값 하나 |

행 248,320개는 토큰(어휘) 하나씩입니다. 실제 가중치 값은 이렇게 복원합니다.

```
실제 값 = 4bit 정수(0~15) × scale + bias        # 64개 묶음마다 scale·bias 하나
```

합치는 단계:

1. **풀기**: `weight`·`scales`·`biases`로 실제 값 행렬 W(248,320 × 2,048)를 복원합니다.
2. **보정 만들기**: ΔW = B·A. A는 한국어 감지기(길이 2,048 벡터 하나), B는 토큰별 "얼마나 누를지"(248,320개 값)입니다. rank 1이라 바깥곱 하나입니다.
3. **더하기**: W + ΔW.
4. **다시 묶기**: 원본과 같은 방식(affine 4bit, group 64)으로 다시 양자화합니다. 보정이 0인 행(B 값이 0인 토큰, 한글 등)은 다시 묶지 않고 원본 비트·scales·biases를 그대로 둡니다.
5. **저장**: 같은 이름(`lm_head.weight/scales/biases`)으로 새 7번 shard에 씁니다. 나머지 286개 텐서는 그대로 옮기고, 이름과 파일 위치가 바뀌지 않으므로 `index.json`은 고칠 필요가 없습니다.

```mermaid
flowchart LR
    Q["원본 7번 shard<br/>lm_head.weight (4bit 묶음)<br/>scales · biases"] -- "1 풀기" --> W["W<br/>248,320 × 2,048"]
    AD["adapter<br/>A (2,048) · B (248,320)"] -- "2 B·A" --> D["ΔW"]
    W --> P(("3 +"))
    D --> P
    P -- "4 다시 묶기<br/>(보정 0인 행은 원본 유지)" --> N["새 lm_head<br/>weight · scales · biases"]
    N -- "5 같은 이름으로 저장" --> S["새 7번 shard<br/>(나머지 286개 텐서 그대로)"]
    O["원본 1~6번 shard, config, tokenizer"] -. "링크" .-> F["새 모델 폴더"]
    S --> F
```

**왜 미리 더해도 되나.** LoRA를 붙인 출력층은 `W·x + B·A·x`를 계산하는데, 이는 `(W + B·A)·x`와 같습니다.
그래서 더한 결과를 원래 자리에 저장해 두면, LoRA 기능이 없는 엔진도 "숫자만 조금 다른 원래 모델"로 그대로 돌립니다.

**반올림 손실.** 다시 묶을 때 값은 4bit 칸(그 묶음의 scale 간격) 중 가까운 칸으로 반올림됩니다.
보정이 한 칸보다 작으면 일부가 깎이거나 사라집니다. 그래서 c19의 강한 한자 단계(-4.81)는 97% 남지만,
약한 라틴 단계 -1.80은 47%, -0.80은 25%만 남습니다([독립 검증](#독립-검증-claude-fable) 참고).

c19에서 보정이 있는 행은 248,320개 중 214,724개이고, 33,596개 행은 원본과 비트 단위로 같습니다.

### 성분 분석

```sh
python scripts/analyze_components.py <원본 peft 폴더> ~/models/Qwen4-35B-A3B-4bit/tokenizer.json -o components.csv
python scripts/analyze_components.py adapter ~/models/Qwen4-35B-A3B-4bit/tokenizer.json --levels 0   # c19 마스크 단계
python figures/make_figures.py   # data/*.csv → figures/*.png
```

## 검증

| 확인 | 결과 |
|---|---|
| `adapter/`가 원본 어댑터의 19번 성분과 같은가 | `lora_A`, `lora_B` 모두 bf16 값 그대로 일치, `B·A`(float32)도 원본 `B[:,19:20]·A[19:20]`과 완전 일치 |
| `merge_mlx.py`로 만든 7번 shard = 시험에 쓴 ko-only v2 shard | **289개 텐서 모두 dtype·shape·값 일치, 파일도 바이트 단위로 동일** (SHA-256 `45acf5b16c744219c74d90a7c56c044cdbef4972152d6cbc88645685be3d2d46`). `lm_head` 외 286개 텐서는 원본과 동일 |
| 원본 37성분 어댑터로 병합 = 시험에 쓴 전체 v2 shard | 바이트 단위로 동일 |
| `analyze_components.py` 출력 = `data/components.csv`, `data/c19_levels.csv` | 37성분 표는 바이트 단위로 동일, 단계 표는 수치 열 모두 일치 |

```sh
python tests/test_langfix.py      # 기본 검사 (합성 데이터 병합, 문자 분류, 어댑터 형식, 그래프 데이터)

# 실제 파일 대조 (선택)
LANGFIX_LORA=<원본 peft 폴더> \
LANGFIX_TOKENIZER=~/models/Qwen4-35B-A3B-4bit/tokenizer.json \
LANGFIX_MODEL=~/models/Qwen4-35B-A3B-4bit \
LANGFIX_REF_SHARD=<비교할 model-00007-of-00007.safetensors> \
python tests/test_langfix.py
```

어댑터 파일 SHA-256: `a61781ea1d6fe8ae91d842ab0582071a524de156ad37d84a31f46b5786eef662`

### 독립 검증 (Claude Fable)

실험 도중 다른 모델(Claude Fable)에게 병합과 시험을 따로 검토받았습니다.

- **병합은 정확**: 다시 계산한 값과 완전 일치, 출력층 외 텐서·설정·링크는 원본과 동일, PEFT 방향·배율(alpha/r = 1) 맞음.
- **ko-only는 "c19만 남긴 것"보다 약함**: 4bit로 다시 묶으며 c19의 약한 단계가 깎임(한자 -4.81은 97% 유지, 라틴 -1.80은 47%, -0.80은 25%만 남음).
  ko-only의 속도 회복 일부는 "다른 언어 성분 제거"가 아니라 "라틴 억제가 약해진 것" 때문일 수 있음.
- 보정이 0인 행도 다시 묶으면 원소 14.8%가 바뀐다는 지적 → **v2 병합(0인 행은 원본 비트 유지)**으로 반영.
- 첫 시험은 표본이 작고(한자 0/6 vs 3/6은 p≈0.09) 서버 조건이 버전마다 달랐다는 지적 → 조건을 맞추고 횟수를 늘려 재시험(위 표).

## 한계

- **표본이 작음**: 문제당 2~4회, 실제 대화 재생은 한 대화(2지점)뿐입니다. 경향으로 읽어 주세요.
- **4bit 재양자화로 c19의 라틴 억제가 약해짐**: -1.80 단계는 47%, -0.80 단계는 25%만 남습니다. 영어 단어 섞임("stabil", "kadar" 등)은 줄긴 해도(답당 4.2 → 2.6) 막지 못합니다.
- **모델이 지어내는 괄호 한자는 못 막음**: 한자 병기 자체는 정상 동작으로 남기므로 지병(地兵), 소은(小邦) 같은 엉터리 병기도 그대로 나올 수 있습니다.
- **의도한 다른 언어는 방해하지 않음**: 중국어·일본어 번역, 한자 병기 요청, 일본어·중국어·영어 질문은 원본과 같이 정상이었습니다(각 1회). 감지기가 "한국어 문장을 쓰는 중"일 때만 켜지는 것으로 보입니다.
- 생각(reasoning) 속 한자는 줄지만 0은 아닙니다(702자 → 40자).
- 한 대의 맥, 한 서버(Splash), 한 추측 디코딩 보조 모델에서만 시험했습니다. 다른 양자화(8bit, GGUF 등)는 시험하지 않았습니다.

시험 방법과 질문 목록은 [`eval/README.md`](eval/README.md)에 있습니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `adapter/` | c19만 뽑은 rank-1 PEFT 어댑터 (`lm_head`, bf16, 약 0.5MB) |
| `scripts/merge_mlx.py` | MLX 양자화 모델 + `lm_head` 어댑터 → 새 모델 폴더 |
| `scripts/extract_adapter.py` | 원본 37성분 어댑터에서 원하는 성분만 뽑기 |
| `scripts/analyze_components.py` | 성분별 문자 억제 표 / 마스크 단계 표 |
| `figures/` | 그래프 PNG와 그리는 스크립트 |
| `data/requests.csv` | Splash 로그의 요청별 기록(입력·출력 토큰, TTFT, tok/s, tok/cycle). `test=retest` 120행이 위 표 |
| `data/hanja_counts.csv` | 재시험의 한자 섞인 답 집계 (요청별 한자 수는 남아 있지 않음) |
| `data/components.csv`, `data/c19_levels.csv` | 성분 분석 결과 (`analyze_components.py`로 재현) |
| `data/A_cosine.csv` | 37개 감지기 벡터 사이 cos 유사도 |
| `eval/` | 시험 방법·질문 목록 |
| `tests/` | 자체 검사 |

## 크레딧과 라이선스

- 원본 LoRA: [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)
  (Apache-2.0, 리비전 `b34eb577a3a488f593a992c8f7a2f82cbf940a67`). 이 저장소의 어댑터는 그 19번 성분을 그대로 떼어 낸 것입니다.
- 기반 모델: Qwen4-35B-A3B (Qwen 팀). MLX 4bit 변환은 `mlx-community/Qwen4-35B-A3B-4bit`. 모델 가중치는 이 저장소에 없습니다.
- 라이선스: [Apache-2.0](LICENSE). 원본 출처는 [NOTICE](NOTICE)에 있습니다.
