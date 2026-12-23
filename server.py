"""음성 모의면접 MCP 서버.

면접 진행(무엇을 언제 물을지)은 에이전트가 맡고, 이 서버는 말하기·듣기·기록만 한다.
start_interview → say / ask 반복 → end_interview. 진행 규칙은 SKILL.md.
"""

import contextlib
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import anyio
from mcp.server.fastmcp import FastMCP

import session
import tts
from stage import Stage
from audio import Endpointer, SpeechDetector, Transcriber, delivery_metrics, play_beep, record_until_silence

TOOL_DIR = Path(__file__).resolve().parent
ASK_KINDS = ["intro", "main", "follow_up", "closing", "other"]

mcp = FastMCP(
    "voice-interview",
    instructions="음성 모의면접 도구. 면접관 역할과 진행 규칙은 voice-interview 스킬(SKILL.md)을 따른다. "
    "start_interview로 시작해 say(말만 하기)와 ask(질문하고 답 듣기)로 진행하고 end_interview로 마친다.",
)

_models = {}
_current = None  # 진행 중인 면접: {"dir", "meta", "turns", "engine", "voice"}
_stage = Stage()  # 3D 면접장 페이지. 웹 서버는 stage=True인 면접을 처음 시작할 때 뜬다
_save_lock = threading.Lock()  # 영상 정보는 웹 서버 스레드에서 세션 파일에 들어온다
tts.on_play = _stage.playing


def _quiet(fn, *args):
    # 라이브러리가 print해도 MCP stdio 전송로(stdout)를 깨뜨리지 않게 stderr로 돌린다.
    # 전송로는 서버 시작 때 원래 stdout 버퍼를 잡아 두므로 여기서 sys.stdout을 바꿔도 영향이 없다.
    with contextlib.redirect_stdout(sys.stderr):
        return fn(*args)


async def _in_thread(fn, *args):
    return await anyio.to_thread.run_sync(_quiet, fn, *args)


def _load_models(engine):
    if "stt" not in _models:
        _models["stt"] = Transcriber()
    if "vad" not in _models:
        _models["vad"] = SpeechDetector()
    if engine != "supertonic":
        return _models["stt"].device, "network"
    tts.load_supertonic()
    return _models["stt"].device, tts.supertonic_device()


def _require_interview():
    if _current is None:
        raise ValueError("진행 중인 면접이 없습니다. start_interview를 먼저 호출하세요.")
    return _current


def _add_turn(turn):
    with _save_lock:
        _current["turns"].append(turn)
        session.save_session(_current["dir"], _current["meta"], _current["turns"])


def _video_recorder(current):
    def on_video(file, started_at):
        with _save_lock:
            current["meta"].setdefault("videos", []).append({"file": file, "started_at": started_at})
            session.save_session(current["dir"], current["meta"], current["turns"])
    return on_video


@mcp.tool()
async def start_interview(
    company: str = "",
    role: str = "",
    mode: str = "인성",
    output_dir: str = "",
    context_files: list[str] | None = None,
    voice: str = "",
    engine: str = "supertonic",
    stage: bool = True,
    record_face: bool = True,
) -> dict:
    """새 음성 모의면접을 시작하고 음성 모델을 올린다(처음 호출은 10초 안팎 걸린다).

    company: 기업명(예: OO기업). 저장 폴더 이름으로 쓰이며 비우면 기본 폴더 바로 아래에 저장한다.
    role: 직무. mode: 면접 유형(인성, 기술, 구조화 면접 등). 저장 폴더 이름에 들어간다.
    output_dir: 세션 저장 기준 폴더 경로. 비우면 VOICE_INTERVIEW_OUTPUT_DIR 환경변수 또는 저장소의 sessions/를 쓴다.
    context_files: 면접관이 근거로 삼은 문서 경로(이력서·자소서·직무기술서, .md/.pdf 등). 피드백 때 다시 읽는다.
    engine: supertonic(로컬 GPU, 기본) 또는 edge(Microsoft 서버로 질문 텍스트 전송, 인터넷 필요, 질문마다 1-2초 더 걸림).
    voice: 면접관 목소리. 비우면 엔진 기본값.
      supertonic: M1-M5(남), F1-F5(여). 기본 M1.
      edge: ko-KR-InJoonNeural(남, 기본), ko-KR-HyunsuMultilingualNeural(남), ko-KR-SunHiNeural(여).
    stage: True면 브라우저에 3D 면접장을 연다. False면 음성만으로 진행한다.
    record_face: stage일 때 지원자 얼굴을 녹화해 세션 폴더 video/에 저장할지(카메라 허용 필요).
      False면 카메라를 켜지 않는다. 지원자는 면접 중에도 페이지의 버튼(R키)으로 녹화를 켜고 끌 수 있다.
    """
    global _current
    if engine not in tts.VOICES:
        raise ValueError(f"engine은 {', '.join(tts.VOICES)} 중 하나여야 합니다.")
    voice = voice or tts.DEFAULT_VOICES[engine]
    if voice not in tts.VOICES[engine]:
        raise ValueError(f"{engine} voice는 {', '.join(tts.VOICES[engine])} 중 하나여야 합니다.")
    now = datetime.now()
    base_dir = Path(output_dir) if output_dir else session.default_output_root()
    out_dir = session.resolve_output_dir(base_dir, company or None, now, mode)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    stt_device, tts_device = await _in_thread(_load_models, engine)

    resolved_contexts = [str(Path(p).resolve()) if Path(p).exists() else p for p in (context_files or [])]
    meta = {"company": company, "role": role, "mode": mode, "context_files": resolved_contexts,
            "engine": engine, "voice": voice, "started_at": now.isoformat(timespec="seconds")}
    _current = {"dir": out_dir, "meta": meta, "turns": [], "engine": engine, "voice": voice}
    session.save_session(out_dir, meta, [])
    stage_url = None
    if stage:
        _stage.start_session(out_dir, {"company": company, "role": role, "mode": mode, "record_face": record_face}, _video_recorder(_current))
        stage_url = _stage.open()
    else:
        _stage.end()  # 이전 면접 페이지가 열려 있으면 녹화를 멈추게 한다
    return {"session_dir": str(out_dir), "stt_device": stt_device, "tts_device": tts_device, "stage_url": stage_url}


@mcp.tool()
async def say(text: str) -> str:
    """면접관이 말만 하고 답을 기다리지 않는다. 시작 인사, 다음 순서 안내, 마무리 인사에 쓴다."""
    current = _require_interview()
    _stage.set_phase("speaking", text)
    await _in_thread(tts.speak, text, current["engine"], current["voice"])
    _stage.set_phase("idle")
    _add_turn({"n": len(current["turns"]) + 1, "kind": "say", "question": text,
               "audio": None, "transcript": None, "metrics": None})
    return "말했습니다."


@mcp.tool()
async def ask(question: str, kind: str = "main", silence_seconds: float = 3.5) -> dict:
    """질문을 소리 내어 읽고, 신호음 뒤 지원자의 답변을 녹음해 받아적은 결과를 돌려준다.

    지원자가 말을 시작한 뒤 silence_seconds초 동안 조용하면 녹음이 끝난다.
    답변을 시작하지 않고 20초가 지나면 무응답으로 끝난다. 생각할 시간이 필요한 질문은 silence_seconds를 늘린다.
    kind: intro(자기소개) / main(본질문) / follow_up(꼬리질문) / closing(마지막으로 할 말) / other.
    돌려주는 값: answer(받아적은 답변, 무응답이면 빈 문자열), heard_speech, duration_sec,
    speech_start_sec(녹음 시작 후 첫 발화까지), long_pause_count(2초 이상 침묵 횟수).
    """
    if kind not in ASK_KINDS:
        raise ValueError(f"kind는 {', '.join(ASK_KINDS)} 중 하나여야 합니다.")
    current = _require_interview()
    n = len(current["turns"]) + 1
    audio_path = current["dir"] / "audio" / f"{n:02d}.wav"

    answer_at = None

    def speak_and_listen():
        nonlocal answer_at
        _stage.set_phase("speaking", question)
        tts.speak(question, current["engine"], current["voice"])
        _stage.set_phase("listening")
        play_beep()
        answer_at = time.time()
        duration, heard = record_until_silence(audio_path, Endpointer(silence_sec=silence_seconds), _models["vad"])
        if not heard:  # 무음에 Whisper를 돌리면 없는 말을 지어낼 수 있다
            return heard, {"text": "", "words": [], "duration": duration}
        _stage.set_phase("processing")
        return heard, _models["stt"].transcribe(audio_path)

    try:
        heard, result = await _in_thread(speak_and_listen)
    finally:
        _stage.set_phase("idle")
    metrics = delivery_metrics(result["words"], result["duration"])
    _add_turn({"n": n, "kind": kind, "question": question, "audio": f"audio/{audio_path.name}",
               "transcript": result["text"], "metrics": metrics, "words": result["words"],
               "silence_seconds": silence_seconds, "answer_at": answer_at})
    return {
        "answer": result["text"],
        "heard_speech": heard,
        "duration_sec": metrics["duration_sec"],
        "speech_start_sec": metrics["speech_start_sec"],
        "long_pause_count": len(metrics["long_pauses"]),
    }


@mcp.tool()
async def end_interview() -> dict:
    """면접을 마치고 세션을 닫는다. 돌려준 feedback_command를 실행하면 새 에이전트가 피드백을 만든다."""
    global _current
    current = _require_interview()
    _current = None
    _stage.end()
    out_dir = current["dir"]
    return {
        "session_dir": str(out_dir),
        "videos": [v["file"] for v in current["meta"].get("videos", [])],
        "transcript": str(out_dir / "transcript.md"),
        "answered_turns": len(session.answered(current["turns"])),
        "feedback_command": f'uv run --project "{TOOL_DIR}" python "{TOOL_DIR / "feedback.py"}" "{out_dir}"',
    }


if __name__ == "__main__":
    mcp.run()
