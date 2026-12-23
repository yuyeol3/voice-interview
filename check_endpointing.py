"""저장된 답변 녹음으로 녹음 종료 판단(Endpointer + SpeechDetector)을 다시 시험한다.

각 답변 녹음 뒤에 그 녹음의 마지막 1초(실제 방 소음)를 20초 이어 붙이고, 일정한 잡음·말이 끝난 뒤 커지는 팬 소리·
딸깍 소리를 섞은 변형도 만든다. Whisper가 받아적은 마지막 단어 시각과 비교해
말이 끝나기 전에 멈춘 경우(끊김)와 마지막 단어 뒤 8초 넘게 지나서야 멈춘 경우(늦음)를 센다.

    uv run python check_endpointing.py "<sessions 폴더>"
"""

import glob
import json
import os
import sys
import wave

import numpy as np

from audio import Endpointer, SpeechDetector

LATE_SEC = 8.0


def read_16k(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    if sr != SpeechDetector.RATE:  # 16kHz가 아닌 기존 녹음 리샘플링
        n = int(len(x) * SpeechDetector.RATE / sr)
        x = np.interp(np.arange(n) * sr / SpeechDetector.RATE, np.arange(len(x)), x)
    return x


def variants(x, last, rng):
    sr = SpeechDetector.RATE
    x = np.concatenate([x, np.tile(x[-sr:], 20)])
    n, t = len(x), np.arange(len(x)) / sr
    yield "원본(+방소음 연장)", x
    for level in (60, 120, 250):
        yield f"상시잡음{level}", x + rng.normal(0, level, n)
    ramp = np.clip((t - last) / 2.0, 0, 1)
    for level in (150, 300, 600):
        yield f"팬{level}", x + rng.normal(0, 1, n) * level * ramp
    click = sr // 40
    for amp in (800, 2000):
        y, pos = x.copy(), int((last + 0.3) * sr)
        while pos < n - click:
            y[pos:pos + click] += rng.normal(0, amp, click)
            pos += int(rng.uniform(0.2, 0.8) * sr)
        yield f"딸깍{amp}", y


def stop_time(x, silence_sec, detector):
    detector.reset()
    endpointer = Endpointer(silence_sec=silence_sec)
    frame = SpeechDetector.FRAME
    audio = np.clip(x, -32768, 32767).astype(np.float32) / 32768
    for i in range(0, len(audio) - frame + 1, frame):
        if endpointer.feed(detector(audio[i:i + frame]), frame / SpeechDetector.RATE):
            return endpointer.t
    return None


def main(root):
    detector, rng, results = SpeechDetector(), np.random.default_rng(0), {}
    for session_path in sorted(glob.glob(os.path.join(root, "**", "session.json"), recursive=True)):
        folder = os.path.dirname(session_path)
        turns = json.load(open(session_path, encoding="utf-8"))["turns"]
        for turn in turns:
            words = turn.get("words")
            if not words:
                continue
            silence = turn.get("silence_seconds", 3.5)  # 이전 기록 호환
            if max([b[0] - a[1] for a, b in zip(words, words[1:])] or [0]) >= silence:
                continue  # 실제로는 침묵 설정을 늘린 질문이라 기본값으로는 비교할 수 없다
            last = words[-1][1]
            x = read_16k(os.path.join(folder, turn["audio"]))
            for name, y in variants(x, last, rng):
                stopped = stop_time(y, silence, detector)
                results.setdefault(name, []).append(None if stopped is None else stopped - last)

    if not results:
        raise SystemExit("검사할 답변 녹음을 찾지 못했습니다.")

    print(f"답변 {len(next(iter(results.values())))}개. 여유 = 멈춘 시각 - 마지막 단어 끝(초)")
    print(f"{'조건':14s} {'끊김':>4s} {'늦음':>4s} {'여유 최소':>8s} {'여유 평균':>8s}")
    for name, margins in results.items():
        done = [m for m in margins if m is not None]
        cut = sum(1 for m in done if m < 0)
        late = sum(1 for m in margins if m is None or m > LATE_SEC)
        print(f"{name:14s} {cut:4d} {late:4d} {min(done, default=0):+8.1f} {np.mean(done) if done else 0:+8.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
