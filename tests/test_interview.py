from datetime import datetime

import numpy as np

import feedback
import session
from audio import Endpointer, SpeechDetector, delivery_metrics
from stage import Stage, envelope

NOW = datetime(2026, 1, 15, 14, 5)


def test_delivery_metrics_counts_pauses_fillers_and_rate():
    words = [(1.0, 1.3, "음,"), (1.4, 2.0, "저는"), (4.5, 5.0, "이제"), (5.1, 7.0, "개발자입니다.")]
    m = delivery_metrics(words, duration=8.0)
    assert m["speech_start_sec"] == 1.0
    assert m["long_pauses"] == [{"at_sec": 2.0, "length_sec": 2.5}]
    assert m["fillers"] == {"음": 1, "이제": 1}
    # 한글 음절 1+2+2+6 = 11, 발화 구간 6초 -> 110음절/분
    assert m["syllables_per_min"] == 110


def test_delivery_metrics_without_speech():
    m = delivery_metrics([], duration=3.0)
    assert m["speech_start_sec"] is None and m["long_pauses"] == []


def run_endpointer(probs, dt=0.1, **kwargs):
    """(말소리 확률, 지속초) 구간들을 차례로 넣고 멈춘 시각을 돌려준다."""
    ep = Endpointer(**kwargs)
    for prob, seconds in probs:
        for _ in range(round(seconds / dt)):
            if ep.feed(prob, dt):
                return round(ep.t, 1), ep.started
    return None, ep.started


def test_endpointer_stops_after_silence_following_speech():
    # 1초 조용하다 2초 말하고 조용해지면, 마지막 말소리(3.0초)에서 3.5초 뒤 멈춘다
    stopped_at, started = run_endpointer([(0.05, 1.0), (0.9, 2.0), (0.05, 10.0)], silence_sec=3.5)
    assert started and stopped_at == 6.5


def test_endpointer_keeps_listening_through_short_pause():
    stopped_at, _ = run_endpointer([(0.9, 1.0), (0.05, 2.0), (0.9, 1.0), (0.05, 10.0)], silence_sec=3.5)
    assert stopped_at == 7.5  # 2초 쉼에서 끊기지 않고 두 번째 발화 끝(4.0초)에서 3.5초 뒤


def test_endpointer_ignores_short_blip_and_times_out_without_speech():
    stopped_at, started = run_endpointer([(0.9, 0.1), (0.05, 30.0)], no_speech_timeout=20.0)
    assert not started and stopped_at == 20.0


def test_endpointer_needs_clear_speech_to_start():
    # 애매한 확률(0.4)은 답변 시작으로 보지 않는다
    _, started = run_endpointer([(0.4, 5.0)], no_speech_timeout=3.0)
    assert not started


def test_endpointer_keeps_speaking_through_uncertain_frames():
    # 말하는 중에는 확률이 0.35 아래로 떨어져야 멈춘 것으로 본다. 0.4가 이어지면 계속 말하는 중
    stopped_at, _ = run_endpointer([(0.9, 1.0), (0.4, 5.0), (0.05, 10.0)], silence_sec=3.5)
    assert stopped_at == 9.5


def test_endpointer_needs_clear_speech_to_resume_after_silence():
    # 말이 멈춘 뒤에는 애매한 확률(0.4)로 다시 말하는 중이 되지 않는다
    stopped_at, _ = run_endpointer([(0.9, 1.0), (0.05, 1.0), (0.4, 5.0)], silence_sec=3.5)
    assert stopped_at == 4.5


def test_speech_detector_hears_no_speech_in_silence():
    detector = SpeechDetector()
    probs = [detector(np.zeros(SpeechDetector.FRAME, np.float32)) for _ in range(30)]
    assert max(probs) < 0.35


def test_output_dir_uses_company_folder_or_base(tmp_path):
    assert session.resolve_output_dir(tmp_path, "예시기업", NOW, "기술") == \
        tmp_path / "예시기업" / "모의면접_기술_20260115-1405"
    assert session.resolve_output_dir(tmp_path, None, NOW, "인성") == \
        tmp_path / "모의면접_인성_20260115-1405"


def test_output_dir_sanitizes_unsafe_chars(tmp_path):
    out = session.resolve_output_dir(tmp_path, '샘플:회사/A', NOW, '기술?면접')
    assert out == tmp_path / "샘플_회사_A" / "모의면접_기술_면접_20260115-1405"


def test_default_output_root_respects_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_INTERVIEW_OUTPUT_DIR", str(tmp_path / "custom"))
    assert session.default_output_root() == tmp_path / "custom"


METRICS = {"duration_sec": 10.0, "speech_start_sec": 0.5, "syllables_per_min": 300, "long_pauses": [], "fillers": {}}
TURNS = [
    {"n": 1, "kind": "say", "question": "면접을 시작하겠습니다.", "audio": None, "transcript": None, "metrics": None},
    {"n": 2, "kind": "intro", "question": "자기소개 부탁드립니다.", "audio": "audio/02.wav",
     "transcript": "안녕하십니까.", "metrics": METRICS},
]
META = {"company": "예시기업", "role": "백엔드", "mode": "인성", "started_at": "2026-01-15T14:05:00", "context_files": []}


def test_transcript_includes_interviewer_lines_and_answers():
    text = session.render_transcript(META, TURNS)
    assert "**면접관**: 면접을 시작하겠습니다." in text
    assert "## 2. 자기소개" in text and "**지원자**: 안녕하십니까." in text


def test_feedback_prompt_skips_interviewer_only_lines():
    prompt = feedback.build_feedback_prompt(META, [], TURNS)
    assert "[2. 자기소개]" in prompt and "면접을 시작하겠습니다" not in prompt


def test_write_feedback_saves_agent_reply(tmp_path, monkeypatch):
    import llm

    session.save_session(tmp_path, META, TURNS)
    monkeypatch.setattr(llm, "ask", lambda prompt, backend, model=None: "## 총평\n좋음")
    path = feedback.write_feedback(tmp_path)
    assert path.read_text(encoding="utf-8") == "## 총평\n좋음\n"


def test_load_contexts_reads_markdown_and_pdf(tmp_path):
    from pypdf import PdfWriter

    md = tmp_path / "a.md"
    md.write_text("이력서 내용", encoding="utf-8")
    pdf = tmp_path / "b.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(pdf, "wb") as f:
        writer.write(f)
    assert session.load_contexts([str(md), str(pdf)]) == [(str(md), "이력서 내용"), (str(pdf), "")]


def test_envelope_follows_loudness():
    rate = 16000
    quiet, loud = np.zeros(rate // 2, np.float32), np.full(rate // 2, 0.5, np.float32)
    values = envelope(np.concatenate([quiet, loud]), rate, fps=10)
    assert values == [0.0] * 5 + [1.0] * 5
    assert envelope(np.zeros(10, np.float32), rate) == []


def test_transcript_marks_answer_position_in_face_video():
    meta = {**META, "videos": [{"file": "video/face_140500.mp4", "started_at": 1000.0}]}
    turns = [TURNS[0], {**TURNS[1], "answer_at": 1161.7}]
    text = session.render_transcript(meta, turns)
    assert "- 얼굴 영상: `video/face_140500.mp4`" in text
    assert "영상 `video/face_140500.mp4` 02:41부터" in text
    assert session.video_position(meta["videos"], 999.0) is None  # 녹화 전에 시작한 답변


def _http(url, data=None):
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST" if data else "GET")) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as error:
        return error.code, b""


def test_stage_serves_state_and_appends_video_chunks(tmp_path):
    import json

    stage = Stage()
    url = stage.serve(port=0)
    recorded = []
    sid = stage.start_session(tmp_path, {"company": "샘플회사"}, lambda file, at: recorded.append((file, at)))
    stage.set_phase("speaking", "자기소개 부탁드립니다.")
    stage.playing(np.full(1600, 0.3, np.float32), 16000)

    status, body = _http(url + "state")
    state = json.loads(body)
    assert status == 200 and state["phase"] == "speaking" and state["text"] == "자기소개 부탁드립니다."
    assert state["envelope"] == [1.0] * 3 and state["info"] == {"company": "샘플회사"}
    assert _http(url)[0] == 200 and _http(url + "vendor/three.module.min.js")[0] == 200

    t0 = datetime(2026, 1, 15, 14, 5, 7).timestamp()
    for chunk in (b"ab", b"cd"):
        assert _http(f"{url}video?session={sid}&ext=mp4&t0={t0}", chunk)[0] == 204
    assert (tmp_path / "video/face_140507.mp4").read_bytes() == b"abcd"
    assert recorded == [("video/face_140507.mp4", t0)]  # 녹화 하나에 한 번만 알린다
    stage.httpd.shutdown()


def test_stage_rejects_unknown_session_bad_ext_and_path_escape(tmp_path):
    stage = Stage()
    url = stage.serve(port=0)
    sid = stage.start_session(tmp_path, {}, lambda *a: None)
    assert _http(f"{url}video?session=wrong&ext=mp4&t0=1", b"x")[0] == 400
    assert _http(f"{url}video?session={sid}&ext=exe&t0=1", b"x")[0] == 400
    assert _http(url + "..%2Fserver.py")[0] == 404 and _http(url + "../stage.py")[0] == 404
    assert not (tmp_path / "video").exists()
    stage.httpd.shutdown()
