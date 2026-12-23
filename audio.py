"""마이크 녹음(말이 끝나면 자동 종료), faster-whisper STT, 녹음에서 뽑는 전달 지표.

MCP 서버 안에서 돌기 때문에 stdout에는 아무것도 쓰지 않는다(stdio 전송로를 깨뜨린다). 안내는 stderr로 보낸다.
"""

import glob
import os
import re
import sys
import wave

import numpy as np

LONG_PAUSE_SECONDS = 2.0
# Whisper는 군말을 지우는 경향이 있어, 군말이 들어간 문장을 hotwords로 줘 받아적게 유도한다.
FILLER_PROMPT = "음, 어... 그러니까 제가 이제 말씀드리면, 네."
FILLERS = {"음", "으음", "어", "어어", "아", "뭔가", "약간", "이제", "그러니까"}
_EPS = 1e-6  # 조각 길이를 계속 더해 생기는 부동소수점 오차 허용


class Endpointer:
    """조각마다 말소리 확률(SpeechDetector)을 받아 답변이 끝났는지 판단한다.

    확률이 on 이상인 조각이 voiced_to_start초 이어지면 답변 시작, 그 뒤 silence_sec초 동안 말소리가 없으면 답변 끝.
    말하는 중에는 확률이 off 아래로 떨어져야 말이 멈춘 것으로 보고, 멈춘 뒤 다시 말하려면 on을 넘어야 한다(Silero 기본값).
    끝까지 말을 시작하지 않으면 no_speech_timeout초, 아무리 길어도 max_sec초에서 멈춘다.

    단순 음량(RMS) 방식은 말이 끝난 뒤 배경 소음이 임계값 근처로 오르거나 팬·딸깍 소리가 섞이면
    녹음이 끝나지 않는 문제가 있어 Silero VAD 기반으로 전환했다.
    """

    def __init__(self, silence_sec=3.5, no_speech_timeout=20.0, max_sec=300.0, voiced_to_start=0.25, on=0.5, off=0.35):
        self.silence_sec = silence_sec
        self.no_speech_timeout = no_speech_timeout
        self.max_sec = max_sec
        self.voiced_to_start = voiced_to_start
        self.on = on
        self.off = off
        self.t = 0.0
        self.voiced = 0.0
        self.started = False
        self.speaking = False
        self.last_voice = 0.0

    def feed(self, prob, dt):
        """True를 돌려주면 녹음을 멈춘다."""
        self.t += dt
        if not self.started:
            self.voiced = self.voiced + dt if prob >= self.on else 0.0
            if self.voiced >= self.voiced_to_start - _EPS:
                self.started = self.speaking = True
                self.last_voice = self.t
            elif self.t >= self.no_speech_timeout - _EPS:
                return True
        else:
            self.speaking = prob >= (self.off if self.speaking else self.on)
            if self.speaking:
                self.last_voice = self.t
            elif self.t - self.last_voice >= self.silence_sec - _EPS:
                return True
        return self.t >= self.max_sec - _EPS


class SpeechDetector:
    """Silero VAD(faster-whisper에 들어 있는 모델)로 16kHz 512샘플(32ms) 조각마다 말소리 확률을 낸다.

    조각 사이에 상태를 이어가므로 녹음을 시작할 때마다 reset한다. CPU에서 조각당 0.1ms 안팎이다.
    """

    RATE = 16000
    FRAME = 512
    CONTEXT = 64

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.context = np.zeros(self.CONTEXT, np.float32)

    def __call__(self, frame):
        """frame: -1에서 1 범위 float32, FRAME 샘플."""
        x = np.concatenate([self.context, frame])[None]
        prob, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = frame[-self.CONTEXT:]
        return float(prob[0])


def play_beep():
    """녹음 시작을 알리는 짧은 신호음."""
    import sounddevice as sd

    rate = 24000
    t = np.arange(int(rate * 0.12)) / rate
    tone = 0.2 * np.sin(2 * np.pi * 880 * t) * np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    sd.play(tone.astype(np.float32), rate)
    sd.wait()


def record_until_silence(path, endpointer, detector, device=None):
    """말이 끝날 때까지 16kHz로 녹음해 WAV로 저장하고 (길이 초, 말소리 감지 여부)를 돌려준다."""
    import sounddevice as sd

    rate, frame = SpeechDetector.RATE, SpeechDetector.FRAME
    detector.reset()
    chunks = []
    with sd.InputStream(samplerate=rate, channels=1, dtype="int16", device=device, blocksize=frame) as stream:
        while True:
            data, _ = stream.read(frame)
            chunks.append(data.copy())
            if endpointer.feed(detector(data[:, 0].astype(np.float32) / 32768), frame / rate):
                break

    samples = np.concatenate(chunks)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return len(samples) / rate, endpointer.started


def _add_cuda_dll_dirs():
    # Windows에서 pip로 설치한 cuBLAS/cuDNN DLL을 ctranslate2가 찾도록 경로에 추가한다.
    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


class Transcriber:
    def __init__(self, model_name="large-v3-turbo", device="auto"):
        if sys.platform == "win32":
            _add_cuda_dll_dirs()
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel

        if device in ("auto", "cuda"):
            try:
                self.model = WhisperModel(model_name, device="cuda", compute_type="float16")
                self.device = "cuda"
                return
            except Exception as error:
                if device == "cuda":
                    raise
                print(f"(GPU 사용 불가, CPU로 전환: {error})", file=sys.stderr)
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        self.device = "cpu"

    def transcribe(self, path):
        # 앞 구간 결과를 다음 구간 힌트로 쓰면(condition_on_previous_text) 답변 끝에서 반복·환각이 생기고,
        # 온도 재시도는 같은 파일도 실행마다 결과가 달라질 수 있다.
        # 둘 다 끄면 군말 힌트가 첫 30초에만 남아 이후 군말이 사라지므로, 구간마다 다시 들어가는 hotwords로 준다.
        segments, info = self.model.transcribe(
            str(path), language="ko", vad_filter=True, word_timestamps=True,
            condition_on_previous_text=False, temperature=0.0, hotwords=FILLER_PROMPT,
        )
        words, texts = [], []
        for segment in segments:
            texts.append(segment.text.strip())
            words += [(float(w.start), float(w.end), w.word.strip()) for w in segment.words or []]
        return {"text": " ".join(texts), "words": words, "duration": float(info.duration)}


def delivery_metrics(words, duration):
    """단어 타임스탬프로 답변 길이, 첫 발화까지 걸린 시간, 말 빠르기, 긴 침묵, 군말 후보를 센다."""
    metrics = {"duration_sec": round(duration, 1)}
    if not words:
        return metrics | {"speech_start_sec": None, "syllables_per_min": None, "long_pauses": [], "fillers": {}}

    syllables = sum(len(re.findall(r"[가-힣]|[A-Za-z0-9]+", w[2])) for w in words)
    speaking_sec = max(words[-1][1] - words[0][0], 0.1)
    pauses = [
        {"at_sec": round(prev[1], 1), "length_sec": round(cur[0] - prev[1], 1)}
        for prev, cur in zip(words, words[1:])
        if cur[0] - prev[1] >= LONG_PAUSE_SECONDS
    ]
    fillers = {}
    for w in words:
        token = re.sub(r"[^\w]", "", w[2])
        if token in FILLERS:
            fillers[token] = fillers.get(token, 0) + 1

    return metrics | {
        "speech_start_sec": round(words[0][0], 1),
        "syllables_per_min": round(syllables / speaking_sec * 60),
        "long_pauses": pauses,
        "fillers": fillers,
    }
