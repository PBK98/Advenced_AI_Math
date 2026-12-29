#!/usr/bin/env bash
# AGENTS.md에 따른 작업당 1회 읽기 전용 리뷰. 자동 재시도하지 않는다.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v claude >/dev/null || { echo "Claude CLI가 필요합니다." >&2; exit 1; }
PYTHON="${PYTHON:-.venv/bin/python}"
mkdir -p .review
"$PYTHON" - <<'PY'
"""프로젝트 소스와 노트북의 텍스트만 리뷰 입력으로 수집한다."""
import json
from pathlib import Path
import re
from urllib.parse import unquote

root = Path.cwd()
paths = [root / name for name in ["README.md", "AGENTS.md", "LICENSE.txt", ".gitignore", "requirements.txt", "requirements-dev.txt"]]
for folder in ["src", "scripts", "tests"]:
    paths.extend(sorted((root / folder).glob("*.py")))
    paths.extend(sorted((root / folder).glob("*.sh")))
paths.extend([root / "outputs/results.json", root / "outputs/SUMMARY.md"])
sections = ["""너는 독립 코드 리뷰어다. 아래 AI 수학 과제 구현을 검토하라.
코드 실행·수정·다른 에이전트 호출 없이 제공된 내용으로만 리뷰하라.
버그, 수식/shape 오류, 과제 누락, 수치 안정성, 재현성, 테스트 누락을 지적하라.
스타일 취향은 제외한다. 각 항목은 [심각도] 파일:위치 - 문제 / 근거 / 수정 제안.
한국어로 답하고 문제가 없으면 '이상 없음'이라고 써라.

요구사항: NumPy 수학, Matplotlib 시각화, 자동미분 금지. 회전/스케일/전단과 면적비 1%,
Power Iteration과 eig 검증 5%, SVD k10/50/100, 중심차분 x² x3 오차1e-4,
Gradient 등고선, 2→2→1 신경망 손계산/shape/역전파/4자리 일치,
GD lr.1 100회 반경.1, Momentum beta.9 원형/타원형 경로,
정규PDF2종/베르누이PMF2종/Softmax 합오차1e-6, MSE/BCE/CE-MLE 유도.
현재 범위는 필수 요구사항만이다. 제외한 선택 과제를 다시 추가하라고 요청하지 마라. 모든 함수·클래스 Docstring.

원문 충돌: lr>=.5 발산은 x²+y²에 틀림(실제 lr>1 발산),
64×64 이하와 k100 충돌(128×128 합성 이미지 선택), y누락은 예시의1 사용,
z2는 중간 반올림 차이, dL/dz1[1]은 재계산 불일치. N 두번째는 분산으로 약속. README에 명시.

unittest 및 전체 실험, 두 실제 커널 노트북 실행을 수행했다.
아래 생성 PNG/NPY/NPZ는 이미지 내용 리뷰 대상이 아니며 코드/문서 경로 연결만 검토하라.
"""]
for path in paths:
    sections.append(f"\n=== {path.relative_to(root)} ===\n{path.read_text()}")
for path in sorted((root / "notebooks").glob("*.ipynb")):
    notebook = json.loads(path.read_text())
    sections.append(f"\n=== {path.relative_to(root)} ===")
    for index, cell in enumerate(notebook["cells"]):
        sections.append(f"\n[cell {index}, {cell['cell_type']}]\n{''.join(cell['source'])}")
        for output in cell.get("outputs", []):
            for text in [output.get("text"), output.get("data", {}).get("text/plain")]:
                if text is not None:
                    sections.append("".join(text) if isinstance(text, list) else text)
            if output.get("output_type") == "error":
                sections.append(f"error: {output.get('ename')}: {output.get('evalue')}")
sections.append("\n=== outputs artifact paths ===\n" + "\n".join(str(p.relative_to(root)) for p in sorted((root / "outputs").rglob("*")) if p.is_file()))
sections.append("\n=== document paths ===\n" + "\n".join(str(p.relative_to(root)) for p in sorted((root / "doc").glob("*.md"))))
sections.append("\n=== document local-link checks ===")
for path in [root / "README.md", *sorted((root / "doc").glob("*.md"))]:
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        if target.startswith(("https://", "http://", "#")):
            continue
        linked = path.parent / unquote(target.split("#", 1)[0])
        sections.append(f"{path.relative_to(root)} -> {target}: {'exists' if linked.exists() else 'MISSING'}")
(root / ".review/review_prompt.txt").write_text("\n".join(sections), encoding="utf-8")
PY
# 전체 소스를 입력에 포함하므로 외부 도구는 모두 비활성화한다.
claude -p --tools "" --strict-mcp-config --setting-sources "" \
  --disable-slash-commands --no-session-persistence \
  < .review/review_prompt.txt > .review/claude_review.md
cat .review/claude_review.md
