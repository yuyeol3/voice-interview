# voice-interview

3D 면접장과 로컬 음성(STT/TTS)·얼굴 녹화를 지원하는 AI 모의면접 MCP 서버 및 에이전트 스킬입니다.

Claude Code, Codex, Antigravity 같은 AI 에이전트가 면접관이 되어 이 서버의 도구로 질문을 소리 내어 읽고 지원자의 답변을 받아적습니다. 무엇을 언제 물을지는 에이전트가 실제 면접관처럼 판단하고, 서버는 말하기·듣기·기록·3D 화면·영상 녹화만 담당합니다. 면접관 진행 규칙은 [SKILL.md](SKILL.md)에 정의되어 있습니다.

![3D 면접장 화면](docs/stage.png)

## 주요 기능

- **3D 면접장 & 립싱크**: 브라우저(`127.0.0.1:47615`)에 three.js 기반 3D 면접장이 열립니다. 면접위원 세 명이 앉아 있으며 질문하는 면접위원장이 TTS 음성의 진폭 곡선에 맞춰 입을 움직입니다. 답변 중에는 고개를 끄덕이고, 다음 질문을 준비할 때는 서류를 내려다봅니다.
- **얼굴 녹화**: 브라우저 `MediaRecorder`로 카메라 화면과 원음을 2초 조각 단위로 서버에 전송해 세션 폴더 `video/`에 이어 붙입니다. 대본의 각 문항에 해당 영상 재생 시점이 함께 기록됩니다.
- **Silero VAD 발화 종료 판단**: 단순 음량(RMS) 대신 Silero VAD 말소리 확률로 답변 시작·종료를 판정해, 배경 소음·팬 소리·딸깍 소리에 녹음이 멈추지 않던 문제를 피합니다.
- **로컬 STT & 전달 지표**: `faster-whisper`(`large-v3-turbo`)로 답변을 받아적고 단어 타임스탬프 기반 전달 지표(답변 길이, 첫 발화 지연, 음절/분, 2초 이상 침묵, 군말 후보)를 계산합니다.
- **로컬 GPU TTS & Edge TTS**: 기본 `supertonic`(Supertonic-3 ONNX, 로컬 실행)을 사용하며 필요 시 `edge`(Microsoft Edge 신경망 음성)를 선택할 수 있습니다.
- **독립 피드백 생성**: 면접이 끝나면 `feedback.py`가 면접관 맥락을 공유하지 않는 새 `claude -p` 또는 `codex exec` 호출로 `feedback.md`를 만듭니다.

## 요구 사항

- Python 3.11 이상 및 [uv](https://docs.astral.sh/uv/)
- 마이크(필수), 웹캠(선택: `record_face=false`로 끌 수 있음)
- GPU(선택, 권장): Windows 환경에서는 CUDA 12 빌드 `onnxruntime-gpu` 및 cuDNN/cuBLAS 패키지가 `pyproject.toml`에 고정되어 있습니다. GPU를 쓸 수 없으면 CPU로 자동 전환됩니다.
- 피드백 생성용 CLI: `claude` 또는 `codex` (PATH에서 실행 가능해야 함)

## 설치

```powershell
git clone https://github.com/yuyeol3/voice-interview.git
cd voice-interview
uv sync
```

- Supertonic-3 음성 모델은 첫 실행 시 `.models/supertonic-3`에 자동으로 내려받아집니다.
- `faster-whisper` 모델(`large-v3-turbo`) 역시 첫 실행 시 Hugging Face 캐시에 자동으로 내려받아집니다.
- `stage/vendor/three.module.min.js`(Three.js r169)가 저장소에 포함되어 있어 별도 프론트엔드 빌드가 필요하지 않습니다.

## MCP 서버 등록

아래 `<PATH_TO_VOICE_INTERVIEW>`를 클론한 절대 경로(예: 슬래시 `/` 구분 경로)로 바꿉니다.

### Claude Code

사용할 작업공간 루트에 `.mcp.json`을 만들고 `.mcp.json.example` 내용을 복사해 경로를 수정합니다.

```json
{
  "mcpServers": {
    "voice-interview": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "<PATH_TO_VOICE_INTERVIEW>",
        "python",
        "<PATH_TO_VOICE_INTERVIEW>/server.py"
      ]
    }
  }
}
```

등록 후 Claude Code를 다시 시작하고 `voice-interview` 서버 사용을 승인합니다. `/mcp`에서 연결 상태를 확인할 수 있습니다.

### Codex

```powershell
codex mcp add voice-interview -- uv run --project "<PATH_TO_VOICE_INTERVIEW>" python "<PATH_TO_VOICE_INTERVIEW>/server.py"
```

답변이 길면 기본 도구 호출 제한 시간을 넘을 수 있으므로 `~/.codex/config.toml`의 `[mcp_servers.voice-interview]` 항목에 타임아웃을 늘려 둡니다.

```toml
tool_timeout_sec = 600
startup_timeout_sec = 30
```

### Antigravity

작업공간의 `.agents/mcp_config.json`에 등록합니다.

```json
{
  "mcpServers": {
    "voice-interview": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "<PATH_TO_VOICE_INTERVIEW>",
        "python",
        "<PATH_TO_VOICE_INTERVIEW>/server.py"
      ],
      "timeoutSeconds": 600
    }
  }
}
```

## 에이전트 스킬 등록

저장소의 [SKILL.md](SKILL.md)를 사용하는 에이전트의 스킬 폴더에 복사하거나 링크합니다.

- Claude Code: `<작업공간>/.claude/skills/voice-interview/SKILL.md`
- Codex / Antigravity: `<작업공간>/.agents/skills/voice-interview/SKILL.md`

## 사용법

에이전트에 다음과 같이 요청합니다.

> "OO기업 백엔드 기술 면접 음성으로 연습해 줘. 이력서는 resume.md 참고해 줘."

에이전트가 문서를 읽고 필요한 설정(면접 유형, 질문 수, 목소리, 얼굴 녹화 여부)을 확인한 뒤 다음 순서로 진행합니다.

`인사 -> 자기소개 -> 본질문 및 꼬리질문 -> 마지막 할 말 -> 마무리 인사 -> 피드백 생성`

- 질문 뒤 신호음이 울리면 답변합니다. 말을 마치고 3.5초(질문에 따라 5-6초) 조용하면 녹음이 자동 종료됩니다.
- 20초 동안 발화를 시작하지 않으면 무응답으로 처리됩니다.
- 처음 한 번 브라우저에서 카메라 허용이 필요합니다(`127.0.0.1:47615`로 고정해 브라우저가 허용을 기억합니다).

### 3D 면접장 단축키

| 키 | 동작 |
|---|---|
| `S` | 자막 켜기/끄기 (기본 꺼짐) |
| `V` | 내 카메라 화면 표시/숨기기 |
| `R` | 얼굴 녹화 켜기/끄기 |
| 마우스 이동 | 시선 미세 이동 |

## MCP 도구

| 도구 | 설명 |
|---|---|
| `start_interview(company, role, mode, output_dir, context_files, voice, engine, stage, record_face)` | 세션 폴더를 만들고 음성 모델을 올립니다. `engine`은 `supertonic`(기본) 또는 `edge`. `stage=true`(기본)면 3D 면접장을 열고 `record_face=true`(기본)면 얼굴 녹화를 시작합니다. |
| `say(text)` | 답변을 기다리지 않고 말만 합니다(인사, 안내). |
| `ask(question, kind, silence_seconds)` | 질문을 읽고 신호음 뒤 답변을 녹음·받아적어 결과와 전달 지표를 돌려줍니다. |
| `end_interview()` | 세션을 닫고 피드백 실행 명령(`feedback_command`)과 녹화 영상 경로를 돌려줍니다. |

### 음성 엔진 및 목소리

- `supertonic` (기본, 로컬): `M1`-`M5`(남성), `F1`-`F5`(여성). 기본 `M1`.
- `edge` (네트워크): `ko-KR-InJoonNeural`(남성, 기본), `ko-KR-HyunsuMultilingualNeural`(남성), `ko-KR-SunHiNeural`(여성).
- 두 엔진이 실패하면 Windows에서는 기본 음성(`System.Speech`)으로 대체하고, 비 Windows 환경에서는 오류를 `stderr`에 기록한 뒤 면접을 계속 진행합니다.

## 세션 저장 구조

기본적으로 저장소 아래 `sessions/`에 저장됩니다. `VOICE_INTERVIEW_OUTPUT_DIR` 환경변수 또는 `start_interview`의 `output_dir` 인자로 기본 폴더를 바꿀 수 있습니다.

```text
sessions/
  <기업명>/
    모의면접_<유형>_<YYYYMMDD-HHMM>/
      transcript.md          면접관 발화와 문답 대본, 전달 지표, 영상 위치
      session.json           전체 기록(단어별 타임스탬프 포함)
      audio/02.wav ...       답변 녹음(번호는 대본 순번)
      video/face_HHMMSS.mp4  얼굴 영상(소리 포함, mp4 또는 webm)
      feedback.md            독립 에이전트가 생성한 피드백
```

답변마다 즉시 저장하므로 중간에 끊겨도 기록이 남습니다. 피드백만 다시 생성하거나 다른 백엔드를 쓰려면 아래처럼 실행합니다.

```powershell
uv run python feedback.py "<세션 폴더>" --backend codex
```

## 구성 파일

| 파일 | 역할 |
|---|---|
| `server.py` | MCP 도구 정의, 세션 상태, 말하기·듣기 순서 제어 |
| `audio.py` | Silero VAD 기반 `Endpointer`/`SpeechDetector`, `faster-whisper` STT, 전달 지표 |
| `tts.py` | Supertonic-3, Edge TTS, Windows 기본 음성 재생 및 오디오 콜백 |
| `stage.py` | 3D 면접장 로컬 HTTP 서버(`127.0.0.1`), 상태 폴링(`/state`), 영상 조각 저장(`/video`) |
| `stage/index.html` | Three.js 3D 면접장 UI, 립싱크, 카메라 녹화 및 업로드 |
| `session.py` | 세션 저장 경로 계산, 대본·JSON 입출력, 참고 문서(`.md`/`.pdf`) 읽기 |
| `feedback.py` | 저장된 세션 기반 피드백 프롬프트 생성 및 저장 |
| `llm.py` | `claude` / `codex` CLI 비대화형 호출 래퍼 |
| `check_endpointing.py` | 저장된 답변 녹음에 소음을 섞어 발화 종료 판단을 재검증하는 스크립트 |
| `tests/test_interview.py` | 단위 테스트 |

## 기술적 참고 사항

- **MCP stdout 보호**: stdio 전송로를 깨뜨리지 않도록 서버는 안내 메시지를 `stderr`로 보내고, 라이브러리 호출 시 `_quiet`로 `stdout`을 리다이렉트합니다.
- **Whisper 환각 억제**: `condition_on_previous_text=False`, `temperature=0.0`을 사용해 끝부분 반복 환각과 비결정적 출력을 줄이고, 군말 힌트는 모든 30초 구간에 적용되도록 `hotwords`로 전달합니다.
- **음량 기반 립싱크**: TTS 재생 직전 오디오를 30fps 구간 RMS 크기로 정규화(`stage.envelope`)해 브라우저가 재생 시작 시각에 맞춰 입 모양을 움직입니다. Windows 대체 음성 사용 시에는 오디오 샘플이 없어 입이 움직이지 않습니다.
- **브라우저 마이크 처리**: `echoCancellation`, `noiseSuppression`, `autoGainControl`을 모두 꺼서 브라우저가 OS 마이크 감도를 변경해 받아적기와 VAD 판단에 영향을 주지 않게 합니다.
- **영상 녹화 이어 붙이기**: Chrome/Edge는 2초 키프레임 간격의 `mp4`(H.264+AAC), 그 외 브라우저는 `webm`으로 녹화합니다. 면접 중 새로고침하거나 녹화를 껐다 켜면 파일 깨짐을 막기 위해 새 파일로 저장합니다.
- **GPU 의존성 고정**: `pyproject.toml`의 Windows CUDA 패키지는 드라이버 CUDA 12.x 호환 조합(`onnxruntime-gpu==1.22.0`, `nvidia-cudnn-cu12==9.5.1.17`)으로 고정되어 있으며, CPU판 `onnxruntime` 덮어쓰기를 `override-dependencies`로 막습니다.
- **모델 유지**: 다음 면접을 빠르게 시작할 수 있도록 MCP 서버 프로세스가 살아 있는 동안 음성 모델은 메모리에 유지됩니다.
- **피드백 한계**: 피드백 에이전트는 오디오나 영상을 직접 보고 듣지 않습니다. 전달 평가는 STT 단어 타임스탬프 추정치에 근거하므로 톤·억양·표정·시선은 사용자가 직접 확인해야 합니다.

## 테스트 및 점검

```powershell
uv run pytest -q
```

저장된 녹음으로 발화 종료 판단을 소음 조건별로 다시 시험하려면:

```powershell
uv run python check_endpointing.py "<sessions 폴더>"
```

## 라이선스

[MIT License](LICENSE). `stage/vendor/three.module.min.js`는 Three.js(r169, MIT License)의 배포 파일입니다.
