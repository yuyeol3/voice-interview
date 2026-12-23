"""저장된 면접 세션으로 피드백을 만든다. 면접관과 맥락을 공유하지 않도록 새 에이전트 호출로 받는다.

uv run python feedback.py "<세션 폴더>" [--backend claude|codex] [--model ...]
"""

import argparse
import json
from pathlib import Path

import llm
import session


def build_feedback_prompt(meta, contexts, turns):
    metrics = "\n".join(
        f"[{t['n']}] {json.dumps(t['metrics'], ensure_ascii=False)}" for t in session.answered(turns)
    )
    return f"""당신은 한국 채용 면접 코치다. 아래 음성 모의면접 기록을 보고 피드백을 Markdown으로 작성하라.

- 기업: {meta.get('company') or '미지정'} / 직무: {meta.get('role') or '미지정'} / 유형: {meta['mode']}

지원자 문서:
{session.format_contexts(contexts)}

문답 (지원자 답변은 음성인식 결과라 오탈자가 있을 수 있다):
{session.format_dialogue(turns)}

녹음에서 측정한 전달 지표 (번호는 문답 번호, STT 단어 타임스탬프 기반 추정치):
duration_sec=답변 녹음 길이, speech_start_sec=녹음 시작 후 첫 발화까지, syllables_per_min=말 빠르기,
long_pauses=2초 이상 침묵(위치·길이), fillers=군말 후보 횟수
{metrics}

작성 형식:
## 총평
3줄 이내. 가장 큰 강점 하나, 가장 시급한 약점 하나.

## 문항별 피드백
문답마다: 질문 의도 / 잘한 점 / 고칠 점(지원자 답변을 짧게 인용해 근거 제시) / 더 나은 답변 방향(지원자 문서와 답변에 있는 사실만 사용, 새 경험·수치를 지어내지 않는다)

## 전달 방식
지표를 문항끼리 비교해 해석한다. 오래 머뭇거린 질문, 침묵이 몰린 지점, 너무 길거나 짧은 답변, 군말 패턴. 수치는 추정치이며 목소리 톤·억양은 판단할 수 없다고 한 줄로 밝힌다.

## 문서와 어긋난 진술
이력서·자소서 등 문서와 다르거나 문서에 없는 진술. 없으면 "없음".

## 다음 연습 우선순위
구체적인 연습 과제 3개.

규칙: 일반론 대신 이 기록에 근거한 지적만 쓴다. "다각적", "체계적", "혁신적" 같은 막연한 표현을 쓰지 않는다."""


def write_feedback(out_dir, backend="claude", model=None):
    out_dir = Path(out_dir)
    meta, turns = session.load_session(out_dir)
    if not session.answered(turns):
        raise SystemExit("답변이 기록된 문답이 없어 피드백을 만들 수 없습니다.")
    prompt = build_feedback_prompt(meta, session.load_contexts(meta.get("context_files") or []), turns)
    path = out_dir / "feedback.md"
    path.write_text(llm.ask(prompt, backend, model) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 면접 세션으로 피드백 생성")
    parser.add_argument("session_dir")
    parser.add_argument("--backend", default="claude", choices=["claude", "codex"])
    parser.add_argument("--model")
    args = parser.parse_args()
    print(f"피드백 저장: {write_feedback(args.session_dir, args.backend, args.model)}")
