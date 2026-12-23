"""세션 저장 위치, 대본·세션 파일, 참고 문서 읽기."""

import json
import os
import re
from pathlib import Path

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "sessions"

KIND_LABELS = {
    "say": "면접관",
    "intro": "자기소개",
    "main": "질문",
    "follow_up": "꼬리질문",
    "closing": "마무리 질문",
    "other": "면접관 질문",
}


def default_output_root() -> Path:
    env = os.environ.get("VOICE_INTERVIEW_OUTPUT_DIR", "").strip()
    return Path(env) if env else DEFAULT_OUTPUT_ROOT


def _safe_name(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]', "_", text.strip())
    return cleaned.strip(".")


def resolve_output_dir(base_dir, company, now, mode) -> Path:
    """기본 저장 폴더 아래 기업별(또는 기본) 세션 폴더 경로를 결정한다."""
    base = Path(base_dir)
    safe_mode = _safe_name(mode) or "일반"
    name = f"모의면접_{safe_mode}_{now:%Y%m%d-%H%M}"
    safe_company = _safe_name(company) if company else ""
    if safe_company:
        return base / safe_company / name
    return base / name


def answered(turns):
    """지원자 답변이 있는 문답만 (면접관 혼잣말 say 제외)."""
    return [t for t in turns if t["kind"] != "say"]


def video_position(videos, at):
    """답변을 시작한 시각(epoch 초)이 얼굴 영상의 어디인지. 그보다 먼저 시작한 마지막 녹화 기준으로 ("video/face_….mp4", "02:41")."""
    started = [v for v in videos if at is not None and v["started_at"] <= at]
    if not started:
        return None
    video = max(started, key=lambda v: v["started_at"])
    sec = int(at - video["started_at"])
    return video["file"], f"{sec // 60:02d}:{sec % 60:02d}"


def render_transcript(meta, turns):
    lines = [
        f"# 모의면접 대본 — {meta.get('company') or '기업 미지정'} {meta.get('role') or ''}".rstrip(),
        "",
        f"- 일시: {meta['started_at']}",
        f"- 유형: {meta['mode']}",
        f"- 참고 문서: {', '.join(meta.get('context_files') or []) or '없음'}",
    ]
    videos = meta.get("videos") or []
    if videos:
        lines.append("- 얼굴 영상: " + ", ".join(f"`{v['file']}`" for v in videos))
    lines.append("")
    for t in turns:
        if t["kind"] == "say":
            lines += [f"**면접관**: {t['question']}", ""]
            continue
        m = t["metrics"]
        position = video_position(videos, t.get("answer_at"))
        video = f" · 영상 `{position[0]}` {position[1]}부터" if position else ""
        lines += [
            f"## {t['n']}. {KIND_LABELS.get(t['kind'], t['kind'])}",
            "",
            f"**면접관**: {t['question']}",
            "",
            f"**지원자**: {t['transcript'] or '(인식된 발화 없음)'}",
            "",
            f"> 음성: `{t['audio']}` · 길이 {m['duration_sec']}초 · 첫 발화 {m.get('speech_start_sec')}초 · "
            f"{m.get('syllables_per_min')}음절/분 · 긴 침묵 {len(m.get('long_pauses', []))}회 · 군말 후보 {m.get('fillers', {})}{video}",
            "",
        ]
    return "\n".join(lines)


def save_session(out_dir, meta, turns):
    (out_dir / "session.json").write_text(
        json.dumps({"meta": meta, "turns": turns}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "transcript.md").write_text(render_transcript(meta, turns), encoding="utf-8")


def load_session(out_dir):
    data = json.loads((Path(out_dir) / "session.json").read_text(encoding="utf-8"))
    return data["meta"], data["turns"]


def load_contexts(paths, base_dir=None):
    root = Path(base_dir) if base_dir else Path.cwd()
    contexts = []
    for p in paths:
        path = Path(p) if Path(p).is_absolute() else root / p
        if path.suffix.lower() == ".pdf":  # 공고·직무기술서가 PDF로 많이 저장돼 있다
            from pypdf import PdfReader

            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            text = path.read_text(encoding="utf-8")
        contexts.append((p, text))
    return contexts


def format_contexts(contexts):
    if not contexts:
        return "(제공된 문서 없음)"
    return "\n\n".join(f'<document path="{p}">\n{text}\n</document>' for p, text in contexts)


def format_dialogue(turns):
    turns = answered(turns)
    if not turns:
        return "(아직 없음)"
    return "\n\n".join(
        f"[{t['n']}. {KIND_LABELS.get(t['kind'], t['kind'])}]\n면접관: {t['question']}\n지원자: {t['transcript'] or '(무응답)'}"
        for t in turns
    )
