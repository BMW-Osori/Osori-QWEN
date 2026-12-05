# Osori-QWEN

오!소리(OSORI) 채팅의 **AI 분석** 모델(`safety-chat`) 튜닝 도구와 결과물입니다.

## 개요

채팅 본문(요약·표·가이드)은 서버 코드가 쓰고, 이 모델은 서버가 계산한 짧은 데이터를 보고 끝의 분석 1~2문장만 씁니다 (AI 서버 CPU가 초당 약 10토큰이라 긴 답은 1분 걸림). Qwen2.5-3B-Instruct를 Apple Silicon Mac에서 MLX LoRA로 튜닝합니다.

**Improved using Qwen.** Qwen Research License에 따라 연구·평가 목적으로만 쓸 수 있습니다 (`NOTICE`).

## 구성

- `make_chat_dataset.py`: 학습 데이터 생성 (`data/`). 질문, 데이터, 정답(기준 분석)을 서빙 코드(`web/answers.py`의 `route`)로 만들므로 [Osori-Presentation](https://github.com/BMW-Osori/Osori-Presentation)을 이 저장소 옆에 받아 두어야 함
- `train.sh`: LoRA 학습
- `export_gguf.sh`: 원본 모델에 합쳐 GGUF로 변환
- `deploy_chat.sh`: q4_0으로 양자화해 AI 서버에 `safety-chat:candidate`로 업로드 (운영 모델은 그대로). AI 서버(ARM)는 q4_0을 전용 커널로 돌려 q4_K_M보다 빠름
- `adapters/`: 현재 운영 모델의 LoRA 어댑터

## 실행

```sh
python3 make_chat_dataset.py
sh train.sh data adapters 430                # 약 8분 (답이 짧아 빠름)
sh deploy_chat.sh adapters <작업 폴더>        # 약 5분, 환경 변수 SSH_KEY·BACKEND·AI로 대상 지정
```

후보를 점검한 뒤 AI 서버에서 교체합니다: `ollama cp safety-chat safety-chat:prev && ollama cp safety-chat:candidate safety-chat`

## 주의

모델에 주는 데이터 형식(Osori-Presentation `web/answers.py`의 각 `*_reply`의 `data`)을 바꾸면 모델이 값을 잘못 옮길 수 있으니 다시 학습하세요. 해석(거리·RSSI)과 권장 행동은 데이터에 미리 넣고 등급(HIGH 등)은 분석 문장에 넣지 않습니다. 3B 모델이 직접 고르게 하면 자주 틀립니다.

## 함께 쓰는 저장소

| 저장소 | 역할 |
| --- | --- |
| [Osori-Hardware](https://github.com/BMW-Osori/Osori-Hardware) | 디바이스 시연 영상, 사진, 3D 프린트 파일 |
| [Osori-FE](https://github.com/BMW-Osori/Osori-FE) | 앱 (Flutter), 디바이스 펌웨어 |
| [Osori-BE](https://github.com/BMW-Osori/Osori-BE) | 백엔드 (Spring Boot, PostgreSQL) |
| [Osori-Presentation](https://github.com/BMW-Osori/Osori-Presentation) | 시연 사이트와 AI 서비스 |
| [Osori-QWEN](https://github.com/BMW-Osori/Osori-QWEN) | 채팅 모델 튜닝 (Qwen2.5-3B) |

오!소리 프로젝트 소개와 진행 과정은 [BMW-Osori 조직 페이지](https://github.com/BMW-Osori)에 있습니다.
