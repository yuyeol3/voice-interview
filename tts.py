"""질문 읽어주기.

supertonic: 로컬 신경망 음성(Supertonic-3, ONNX). GPU에서 질문 하나 0.3초 안팎, 서버 전송 없음. 기본값.
edge: Microsoft Edge 신경망 음성(edge-tts). 질문 텍스트가 Microsoft 서버로 전송되고 인터넷이 필요하다.
local: Windows 기본 음성(System.Speech, 한국어 Microsoft Heami). 오프라인이지만 기계음이다.
supertonic·edge가 실패하면 local로 대신 읽는다.
"""

import asyncio
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ENGINES = ["supertonic", "edge", "local", "off"]
DEFAULT_VOICES = {"supertonic": "M1", "edge": "ko-KR-InJoonNeural"}
VOICES = {
    "supertonic": ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"],
    "edge": ["ko-KR-InJoonNeural", "ko-KR-HyunsuMultilingualNeural", "ko-KR-SunHiNeural"],
}
SUPERTONIC_MODEL_DIR = Path(__file__).resolve().parent / ".models" / "supertonic-3"
SUPERTONIC_BASE_SPEED = 1.05  # supertonic 기본값

# 텍스트는 stdin(UTF-8)으로 넘겨 따옴표·특수문자 이스케이프 문제를 피한다.
_SAPI_SCRIPT = (
    "[Console]::InputEncoding=[Text.Encoding]::UTF8;"
    "Add-Type -AssemblyName System.Speech;"
    "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "$v=$s.GetInstalledVoices()|?{$_.VoiceInfo.Culture.Name -eq 'ko-KR'}|select -First 1;"
    "if($v){$s.SelectVoice($v.VoiceInfo.Name)};"
    "$s.Rate={rate};"
    "$s.Speak([Console]::In.ReadToEnd())"
)

_supertonic = None
on_play = None  # 소리를 내기 직전에 (samples, rate)로 불린다. 3D 면접장이 면접관 입 모양을 맞추는 데 쓴다.


def _play(samples, rate):
    import sounddevice as sd

    if on_play:
        on_play(samples, rate)
    sd.play(samples, rate)
    sd.wait()


def speak_local(text, rate_pct=0):
    if sys.platform != "win32":
        raise RuntimeError("Windows 기본 음성(System.Speech)은 Windows에서만 지원됩니다.")
    rate = max(-10, min(10, round(rate_pct / 10)))
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_SCRIPT.replace("{rate}", str(rate))],
        input=text.encode("utf-8"),
        stdout=subprocess.DEVNULL,  # MCP stdio 전송로를 깨뜨리지 않게
        check=True,
    )


def load_supertonic():
    """처음 한 번 모델을 GPU(불가하면 CPU)에 올리고 워밍업한다. 첫 질문이 늦어지지 않게 세션 시작 때 부른다."""
    global _supertonic
    if _supertonic is None:
        import onnxruntime
        import supertonic.loader

        onnxruntime.preload_dlls()  # pip로 설치한 CUDA·cuDNN DLL을 찾게 한다
        onnxruntime.set_default_logger_severity(3)  # GPU 세션 생성 때 찍히는 Memcpy 경고를 숨긴다
        # supertonic은 CPU provider만 쓰도록 고정돼 있어 모듈 상수를 바꿔 GPU를 쓴다 (supertonic 1.3.1 기준)
        supertonic.loader.DEFAULT_ONNX_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _supertonic = supertonic.TTS(model_dir=SUPERTONIC_MODEL_DIR)
        _supertonic.synthesize("준비", voice_style=_supertonic.get_voice_style("M1"), lang="ko")
    return _supertonic


def supertonic_device():
    session = next(v for v in vars(load_supertonic().model).values() if hasattr(v, "get_providers"))
    return "cuda" if "CUDAExecutionProvider" in session.get_providers() else "cpu"


def speak_supertonic(text, voice, rate_pct=0):
    engine = load_supertonic()
    wav, _ = engine.synthesize(
        text, voice_style=engine.get_voice_style(voice), lang="ko",
        speed=SUPERTONIC_BASE_SPEED * (1 + rate_pct / 100),
    )
    _play(wav.squeeze(), engine.sample_rate)


def synthesize_edge(text, path, voice, rate_pct=0):
    import edge_tts

    asyncio.run(edge_tts.Communicate(text, voice, rate=f"{rate_pct:+d}%").save(str(path)))


def play_file(path):
    import av
    import numpy as np

    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=24000)
        chunks = [f.to_ndarray().reshape(-1) for frame in container.decode(audio=0) for f in resampler.resample(frame)]
    _play(np.concatenate(chunks), 24000)


def speak_edge(text, voice, rate_pct=0):
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        synthesize_edge(text, path, voice, rate_pct)
        play_file(path)
    finally:
        os.remove(path)


def speak(text, engine="supertonic", voice=None, rate_pct=0):
    """다 읽을 때까지 기다린다. rate_pct: -50 - 50 (%)."""
    if engine == "off":
        return
    voice = voice or DEFAULT_VOICES.get(engine)
    try:
        if engine == "supertonic":
            return speak_supertonic(text, voice, rate_pct)
        if engine == "edge":
            return speak_edge(text, voice, rate_pct)
    except Exception as error:
        print(f"({engine} 음성 실패, Windows 음성으로 대신 읽습니다: {error})", file=sys.stderr)
    try:
        speak_local(text, rate_pct)
    except Exception as fallback_error:
        print(f"(대체 음성 재생 실패: {fallback_error})", file=sys.stderr)
