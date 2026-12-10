# 설치 안내 (Apple Silicon Mac + MLX)

이 문서대로 하면 원본 모델 폴더는 그대로 두고, 한국어 보정이 들어간 **새 모델 폴더**가 하나 생깁니다.
명령을 직접 치기 귀찮다면 맨 아래 [AI 도구에게 맡기기](#ai-도구에게-맡기기)의 프롬프트를 Claude Code·Codex 등에 붙여 넣으세요.

## 필요한 것

| 항목 | 내용 |
|---|---|
| 컴퓨터 | Apple Silicon Mac (M1 이상), macOS |
| Python | 3.12 (`python3.12 --version`으로 확인. 없으면 `brew install python@3.12`) |
| 디스크 | 원본 모델 약 30GB + 새 폴더 약 1GB (`--copy`로 만들면 약 31GB 추가) |
| 메모리 | 모델 파일(약 30GB)을 통째로 올리므로 그보다 넉넉한 통합 메모리가 필요하고, 문맥이 길수록 더 씁니다. 시험 환경은 M1 Max 64GB였습니다. |

아래 예시는 모델을 `~/models` 아래에 둔다고 가정합니다. 다른 곳에 두었다면 경로만 바꾸세요.

## 1. 저장소 받기와 Python 환경

```sh
git clone https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix.git
cd qwen4-35b-a3b-ko-langfix
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -U huggingface_hub     # 원본 모델을 받을 hf 명령. 이미 모델이 있으면 생략
```

이후 명령은 모두 이 폴더에서, venv를 켠 상태(`. .venv/bin/activate`)로 실행합니다.

## 2. 원본 모델 받기 (이미 있으면 건너뛰기)

먼저 이미 있는지 확인합니다.

```sh
ls ~/models/Qwen4-35B-A3B-4bit/model-00007-of-00007.safetensors
```

파일이 보이면 3단계로 넘어갑니다. 없으면 받습니다(약 30GB).

```sh
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit
```

도중에 끊겨도 같은 명령을 다시 실행하면 이어서 받습니다. 다 받으면 `model-00001-of-00007.safetensors` ~ `model-00007-of-00007.safetensors`, `config.json`,
`model.safetensors.index.json`, `tokenizer.json` 등이 들어 있어야 합니다.

> 1·2단계 순서: `hf` 명령이 1단계에서 venv에 설치되므로 저장소를 먼저 받습니다. 다른 방법으로 `hf`가 이미 설치돼 있다면 순서는 상관없습니다.

## 3. 합치기

```sh
python scripts/merge_mlx.py ~/models/Qwen4-35B-A3B-4bit adapter ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
```

- 인자 순서: `<원본 모델 폴더> <어댑터 폴더(이 저장소의 adapter)> <새 폴더>`. 새 폴더는 **없는 이름**이어야 합니다(덮어쓰기 방지).
- 보통 1분 안쪽에 끝나고, 마지막에 `wrote .../model-00007-of-00007.safetensors (scale=1.0, group_size=64, bits=4)`가 찍힙니다.
- 링크 대신 파일을 통째로 복사하려면 끝에 `--copy`를 붙입니다(약 31GB 추가, 원본을 옮기거나 지워도 새 폴더가 동작).

결과 확인:

```sh
ls -l ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
```

`model-00007-of-00007.safetensors`만 약 1GB(1,068,319,115바이트)의 실제 파일이고, 나머지는 모두 `-> .../Qwen4-35B-A3B-4bit/...` 처럼
원본을 가리키는 링크(줄 맨 앞이 `l`)여야 합니다.

## 4. 제대로 됐는지 확인

```sh
shasum -a 256 ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only/model-00007-of-00007.safetensors
```

결과가 아래 값과 **완전히 같아야** 합니다.

```
45acf5b16c744219c74d90a7c56c044cdbef4972152d6cbc88645685be3d2d46
```

다르면 원본 모델이 `mlx-community/Qwen4-35B-A3B-4bit`의 다른 판이거나, 받다가 파일이 깨졌을 수 있습니다.
원본 7번 파일을 다시 받고, 새 폴더를 지운 뒤 3단계를 다시 하세요.

```sh
hf download mlx-community/Qwen4-35B-A3B-4bit model-00007-of-00007.safetensors --local-dir ~/models/Qwen4-35B-A3B-4bit --force-download
```

## 5. 쓰는 법

원본 모델 경로를 지정하던 곳에 **새 폴더 경로**를 넣으면 됩니다. 폴더 형식(설정·토크나이저·shard 구성)은 원본과 똑같고 숫자만 조금 다릅니다.

| 엔진 | 상태 |
|---|---|
| **Splash 1.8.0-m1** | **직접 시험함.** 모델 경로만 새 폴더로 바꿈. 추측 디코딩 보조 모델(DFlash2 등)은 원본용을 그대로 씀 |
| mlx-lm (`mlx_lm.server --model <새 폴더>` 등) | 직접 시험 안 함. 원본과 같은 형식이라 원본이 돌아가면 같은 방식으로 지정하면 될 것 |
| LM Studio 등 MLX 모델 폴더를 읽는 앱 | 직접 시험 안 함. 위와 같음 |

추측 디코딩을 쓴다면 보조 모델은 바꾸지 않습니다(원본용 그대로).

## 5-1. 다른 엔진에서 쓰기 (직접 확인 안 함)

실제 시험은 Splash-M1 1.8.0-m1에서 합친 폴더로만 했습니다. 아래는 각 엔진 문서 기준으로 이런 식으로 쓸 수 있다는 안내일 뿐, 직접 확인하지 않았습니다.

| 엔진 | 방식 | 메모 |
|---|---|---|
| Splash-M1 | 합친 폴더 | 시험함. LoRA 기능 없음 |
| mlx-lm · LM Studio(MLX) | 합친 폴더를 모델로 지정 | 어댑터 옵션은 자체 형식이라 이 PEFT 파일을 바로 못 쓸 수 있음 |
| transformers + PEFT | 실행 시 어댑터 붙이기 | 표준 PEFT 형식이라 원리상 가능. 원본 정밀도 모델이라 메모리가 큼 |
| llama.cpp | GGUF LoRA로 변환 뒤 `--lora` | 원저자 GGUF LoRA는 37성분 전체라 속도 손해가 있을 수 있음 |
| vLLM | LoRA 기능 사용 | `lm_head`만 고치는 LoRA를 지원하는지 불확실 |

## 6. 되돌리기

새 폴더만 지우면 끝입니다. 원본 폴더는 한 바이트도 바뀌지 않습니다.

```sh
rm -r ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only
```

반대로, 새 폴더의 대부분은 원본을 가리키는 링크라서 **원본을 지우면 새 폴더도 쓸 수 없습니다**(`--copy`로 만든 경우는 예외).

## 7. 자주 묻는 것

**원본 모델을 다른 곳으로 옮겼더니 새 폴더가 안 열려요.**
링크가 옛 위치를 가리키고 있어서 깨진 것입니다. 새 폴더를 지우고 옮긴 경로로 3단계를 다시 실행하세요.
앞으로도 옮길 일이 있다면 `--copy`로 만들어 두면 원본과 무관하게 동작합니다.

**디스크가 부족해요.**
기본(링크) 방식은 약 1GB만 더 씁니다. `--copy`는 약 31GB가 더 필요하니 쓰지 마세요.
원본 30GB를 받을 공간이 없다면 외장 디스크에 받아도 되지만, 그 경우 새 폴더도 외장 디스크가 연결돼 있어야 동작합니다.

**GGUF / llama.cpp를 써요.**
이 저장소의 `merge_mlx.py`는 MLX 4bit 모델 전용입니다. `adapter/`는 PEFT 형식(`lm_head` LoRA, rank 1)이라 llama.cpp에서 쓰려면
GGUF LoRA로 변환해야 하는데, 이 경로는 **시험하지 않았습니다.** 원본 저자(LPFchan)가 GGUF LoRA를 따로 배포하지만,
그것은 37개 성분 **전체**라 이 저장소의 "한국어 성분(c19)만" 판과는 다릅니다(속도 영향이 다를 수 있음, README 참고).

**8bit 등 다른 MLX 양자화에도 되나요?**
스크립트는 `config.json`의 `quantization` 값을 읽어 같은 방식으로 다시 묶으므로 동작은 할 것이지만, 시험한 것은 4bit뿐이고 4단계의 SHA-256 값도 4bit 전용입니다.

## AI 도구에게 맡기기

아래 블록을 통째로 복사해 Claude Code, Codex 등 코딩 에이전트에 붙여 넣으세요. 모델 위치가 다르면 `~/models` 부분만 고치면 됩니다.

```text
Apple Silicon Mac에 Qwen4-35B-A3B 한국어 보정 모델을 만들어 줘.
안내 문서: https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix/blob/main/INSTALL.md (이 문서대로 진행)

1. https://github.com/jaymunsh/qwen4-35b-a3b-ko-langfix 를 clone하고, 그 폴더에서 python3.12로 .venv를 만든 뒤
   `pip install -r requirements.txt` 와 `pip install -U huggingface_hub` 를 실행해.
2. 원본 모델 ~/models/Qwen4-35B-A3B-4bit 에 model-00007-of-00007.safetensors 가 있는지 확인해.
   없을 때만 `hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit` 로 받아(약 30GB, 디스크 여유 먼저 확인).
3. `python scripts/merge_mlx.py ~/models/Qwen4-35B-A3B-4bit adapter ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only` 를 실행해.
   새 폴더가 이미 있으면 지우지 말고 나에게 물어봐.
4. `shasum -a 256 ~/models/Qwen4-35B-A3B-4bit-langfix-ko-only/model-00007-of-00007.safetensors` 결과가
   45acf5b16c744219c74d90a7c56c044cdbef4972152d6cbc88645685be3d2d46 와 같은지 대조해.

규칙:
- 원본 모델 폴더(~/models/Qwen4-35B-A3B-4bit) 안의 파일은 절대 수정·이동·삭제하지 마.
- 모델을 실행하거나 서버를 띄우지 마. 파일 만들기와 확인까지만 해.
- Splash가 아닌 엔진이면 INSTALL.md의 다른 엔진 절을 먼저 읽고, 직접 확인되지 않은 방법이라는 점을 사용자에게 알릴 것.

끝나면 다음을 보고해: 새 폴더의 전체 경로, `ls -l` 결과 요약(실제 파일과 링크 구분), SHA-256 값과 일치 여부.
```
