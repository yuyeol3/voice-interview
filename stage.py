"""3D 면접장 화면과 얼굴 녹화.

start_interview 때 127.0.0.1에 작은 웹 서버를 띄우고 브라우저로 stage/index.html을 연다.
페이지는 /state를 0.2초마다 읽어 면접관 입 모양·자막·녹화 표시를 맞추고, 카메라 영상(소리 포함)을
MediaRecorder로 2초마다 잘라 /video에 올린다. 서버는 조각을 세션 폴더 video/에 이어 붙이므로 중간에 끊겨도 남는다.
답변 녹음·받아적기는 지금처럼 sounddevice·Whisper가 맡고, 영상 속 소리는 다시 보기용이다.
"""

import json
import secrets
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

STATIC_DIR = Path(__file__).resolve().parent / "stage"
PORT = 47615  # 포트가 같아야 브라우저가 카메라 허용을 기억한다. 쓰는 중이면 빈 포트로 띄운다.
ENVELOPE_FPS = 30
VIDEO_EXTS = {"mp4", "webm"}
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",  # 모듈 스크립트는 JS MIME이 아니면 브라우저가 거부한다
    ".css": "text/css; charset=utf-8",
}
POLL_STALE_SECONDS = 3.0  # 이보다 오래 페이지가 상태를 읽지 않았으면 닫힌 것으로 보고 새로 연다


def envelope(samples, rate, fps=ENVELOPE_FPS):
    """음성을 1/fps초 구간으로 나눈 크기(0~1). 브라우저가 이 값으로 면접관 입을 벌린다."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    hop = max(1, round(rate / fps))
    n = len(samples) // hop
    if n == 0:
        return []
    rms = np.sqrt((samples[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    peak = float(np.percentile(rms, 95))  # 최댓값 대신 95%로 맞춰 튀는 소리 하나에 입이 덜 벌어지지 않게
    if peak <= 0:
        return [0.0] * n
    return np.clip(rms / peak, 0, 1).round(2).tolist()


class Stage:
    """브라우저 면접장과 주고받는 상태. MCP 도구 스레드와 HTTP 스레드가 함께 쓰므로 lock으로 묶는다."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"session": None, "phase": "waiting", "text": "", "envelope": None, "t0": 0.0, "info": {}}
        self.sessions = {}  # session id -> {"dir": Path, "on_video": (file, started_at) 콜백}
        self.last_poll = 0.0
        self.httpd = None

    # --- MCP 서버가 부르는 쪽 ---

    def start_session(self, out_dir, info, on_video):
        """새 면접을 알린다. 페이지는 session이 바뀌면 녹화를 새로 시작한다. 돌려준 id를 모르면 영상을 올릴 수 없다."""
        sid = secrets.token_hex(8)
        with self.lock:
            self.sessions[sid] = {"dir": Path(out_dir), "on_video": on_video}
            self.state = {"session": sid, "phase": "idle", "text": "", "envelope": None, "t0": time.time(), "info": info}
        return sid

    def set_phase(self, phase, text=None):
        """idle(면접관이 메모 중) / speaking / listening(답변 녹음 중) / processing(받아적는 중) / ended."""
        with self.lock:
            self.state["phase"] = phase
            if text is not None:
                self.state["text"] = text
            if phase == "speaking":  # 소리가 나기 전까지는 입을 다문다. playing이 곡선을 채운다
                self.state["envelope"] = None

    def playing(self, samples, rate):
        """tts가 소리를 내기 직전에 부른다."""
        values = envelope(samples, rate)
        with self.lock:
            self.state.update(envelope=values, t0=time.time())

    def end(self):
        self.set_phase("ended")

    def snapshot(self):
        with self.lock:
            self.last_poll = time.time()
            return dict(self.state)

    def save_chunk(self, sid, ext, t0, body):
        """영상 조각을 이어 붙인다. 녹화 하나(t0가 같은 조각들)가 파일 하나다. 잘못된 요청이면 False."""
        if ext not in VIDEO_EXTS or not body:
            return False
        try:
            started_at = float(t0)
        except (TypeError, ValueError):
            return False
        with self.lock:
            target = self.sessions.get(sid)
        if target is None:
            return False
        rel = f"video/face_{datetime.fromtimestamp(started_at):%H%M%S}.{ext}"
        path = target["dir"] / rel
        first = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            f.write(body)
        if first:
            target["on_video"](rel, started_at)
        return True

    # --- 웹 서버 ---

    def serve(self, port=PORT):
        """처음 한 번만 띄운다. 돌려주는 값은 페이지 주소."""
        if self.httpd is None:
            handler = _make_handler(self)
            try:
                self.httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
            except OSError:
                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            self.httpd.daemon_threads = True
            threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/"

    def open(self):
        """페이지가 열려 있지 않으면 기본 브라우저로 연다."""
        url = self.serve()
        if time.time() - self.last_poll > POLL_STALE_SECONDS:
            webbrowser.open(url)
        return url


def _make_handler(stage):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 기본값은 요청마다 stderr에 한 줄씩 찍는다
            pass

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/state":
                return self._send(200, "application/json", json.dumps(stage.snapshot()).encode())
            file = (STATIC_DIR / (path.lstrip("/") or "index.html")).resolve()
            if not file.is_relative_to(STATIC_DIR) or not file.is_file() or file.suffix not in CONTENT_TYPES:
                return self._send(404, "text/plain", b"not found")
            self._send(200, CONTENT_TYPES[file.suffix], file.read_bytes())

        def do_POST(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                ok = url.path == "/video" and stage.save_chunk(query.get("session"), query.get("ext"), query.get("t0"), body)
            except Exception as error:  # 디스크 오류 등. 면접 진행은 계속한다
                print(f"(영상 저장 실패: {error})", file=sys.stderr)
                ok = False
            self._send(204 if ok else 400, "text/plain", b"")

        def _send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler
