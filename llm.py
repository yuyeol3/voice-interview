"""claude / codex CLI를 비대화형으로 호출하는 경계. 프롬프트는 stdin으로 넘기고 최종 답변 텍스트만 돌려준다."""

import os
import shutil
import subprocess
import tempfile

TIMEOUT_SECONDS = 300


def _require(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"'{name}' CLI를 PATH에서 찾지 못했습니다.")
    return path


def ask(prompt, backend="claude", model=None):
    if backend == "claude":
        cmd = [_require("claude"), "-p", "--tools", "", "--no-session-persistence", "--output-format", "text"]
        if model:
            cmd += ["--model", model]
        result = subprocess.run(cmd, input=prompt, capture_output=True, encoding="utf-8", timeout=TIMEOUT_SECONDS)
        if result.returncode != 0:
            raise RuntimeError(f"claude 호출 실패: {result.stderr.strip() or result.stdout.strip()}")
        return result.stdout.strip()

    if backend == "codex":
        fd, out_path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            cmd = [_require("codex"), "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
                   "--color", "never", "-o", out_path]
            if model:
                cmd += ["-m", model]
            cmd.append("-")
            result = subprocess.run(cmd, input=prompt, capture_output=True, encoding="utf-8", timeout=TIMEOUT_SECONDS)
            if result.returncode != 0:
                raise RuntimeError(f"codex 호출 실패: {result.stderr.strip()[-2000:]}")
            with open(out_path, encoding="utf-8") as f:
                return f.read().strip()
        finally:
            os.remove(out_path)

    raise ValueError(f"알 수 없는 backend: {backend}")
