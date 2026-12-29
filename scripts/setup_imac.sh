#!/bin/bash
# sudo 없이: 설치용 venv 진입 → uv 설치 → Python 설치 → 실행용 venv/의존성 설치.
# macOS 기본 Bash 3.2에서 실행 가능하다. source하지 말고 bash로 실행한다.
# 호출한 셸에 함수나 옵션을 남기기 전에 실행 방법부터 검사한다.
if [ -z "${BASH_VERSION:-}" ]; then
    printf 'bash scripts/setup_imac.sh 로 실행하세요.\n' >&2
    return 1 2>/dev/null || exit 1
fi
if [ "${BASH_SOURCE[0]}" != "$0" ]; then
    printf 'source 대신 bash scripts/setup_imac.sh 로 실행하세요.\n' >&2
    return 1
fi
set -euo pipefail

usage() {
    # 설치·실행 옵션을 안내한다.
    cat <<'HELP'
사용법: bash scripts/setup_imac.sh [--setup-only] [-- 프로젝트 인자...]

기본: 환경 설치 후 python -m src 실행
--setup-only: 환경과 의존성만 설치
--help: 도움말

최초 설치용 python3(venv와 pip 지원) 및 인터넷 연결이 필요합니다.
모든 설치는 프로젝트 .tools/와 .venv/ 안에 이루어집니다. sudo는 사용하지 않습니다.
HELP
}

fail() {
    # 오류 원인을 출력하고 중단한다.
    printf '오류: %s\n' "$*" >&2
    exit 1
}

SETUP_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --setup-only) SETUP_ONLY=1; shift ;;
        --help|-h) usage; exit 0 ;;
        --) shift; break ;;
        *) usage >&2; fail "알 수 없는 옵션: $1" ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_ROOT"
PROJECT_PYTHON_VERSION="3.14.7"
BOOTSTRAP_DIR="$PROJECT_ROOT/.tools/uv-venv"
RUNTIME_DIR="$PROJECT_ROOT/.venv"
BOOTSTRAP_PYTHON="$BOOTSTRAP_DIR/bin/python"
RUNTIME_PYTHON="$RUNTIME_DIR/bin/python"

# 시스템 Python·pip 설정 대신 프로젝트 안의 설치 경로와 캐시를 사용한다.
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.tools/python"
export UV_PYTHON_BIN_DIR="$PROJECT_ROOT/.tools/python-bin"
export UV_CACHE_DIR="$PROJECT_ROOT/.tools/uv-cache"
export PIP_CACHE_DIR="$PROJECT_ROOT/.tools/pip-cache"
export PIP_REQUIRE_VIRTUALENV=true
export UV_NO_CONFIG=true
mkdir -p "$PROJECT_ROOT/.tools"

printf '\n[1/4] 설치용 venv 생성 및 진입\n'
if [[ ! -x "$BOOTSTRAP_PYTHON" ]]; then
    command -v python3 >/dev/null 2>&1 || fail "최초 venv를 만들 python3가 없습니다. 교육장에 제공된 Python 3 경로를 PATH에 추가하세요."
    python3 -m venv "$BOOTSTRAP_DIR"
fi
"$BOOTSTRAP_PYTHON" -c 'import sys, venv; assert sys.prefix != sys.base_prefix' \
    || fail "설치용 venv가 손상됐습니다. .tools/uv-venv를 다른 이름으로 옮긴 뒤 다시 실행하세요."
source "$BOOTSTRAP_DIR/bin/activate"

printf '\n[2/4] 설치용 venv 안에 uv 설치\n'
"$BOOTSTRAP_PYTHON" -m pip install --disable-pip-version-check 'uv==0.14.0'
UV_EXECUTABLE="$BOOTSTRAP_DIR/bin/uv"
"$UV_EXECUTABLE" --version

printf '\n[3/4] 프로젝트용 Python %s 설치\n' "$PROJECT_PYTHON_VERSION"
# --no-bin으로 사용자 전역 실행 파일이나 셸 설정을 변경하지 않는다.
"$UV_EXECUTABLE" python install "$PROJECT_PYTHON_VERSION" --no-bin
# find의 --system은 venv를 검색에서 제외할 뿐 시스템에 설치하는 옵션이 아니다.
MANAGED_PYTHON="$("$UV_EXECUTABLE" python find --system --managed-python "$PROJECT_PYTHON_VERSION")"
MANAGED_PREFIX="$("$MANAGED_PYTHON" -c 'import sys; print(sys.base_prefix)')"

printf '\n[4/4] 실행용 .venv 생성·진입 및 의존성 설치\n'
# 버전·기반 Python·경로가 다른 기존 환경은 삭제하지 않고 보관한다.
if [[ -e "$RUNTIME_DIR" || -L "$RUNTIME_DIR" ]]; then
    if ! "$RUNTIME_PYTHON" - "$PROJECT_PYTHON_VERSION" "$MANAGED_PREFIX" "$RUNTIME_DIR" 2>/dev/null <<'PY'
import os
import sys

expected = tuple(map(int, sys.argv[1].split(".")))
matches = (sys.version_info[:3] == expected
           and sys.prefix != sys.base_prefix
           and os.path.realpath(sys.base_prefix) == os.path.realpath(sys.argv[2])
           and os.path.realpath(sys.prefix) == os.path.realpath(sys.argv[3]))
sys.exit(0 if matches else 1)
PY
    then
        BACKUP_DIR="$PROJECT_ROOT/.venv-backup.$(date +%Y%m%d-%H%M%S).$$"
        mv "$RUNTIME_DIR" "$BACKUP_DIR"
        printf '기존 환경 보관: %s\n' "$BACKUP_DIR"
    fi
fi
if [[ ! -x "$RUNTIME_PYTHON" ]]; then
    "$UV_EXECUTABLE" venv --python "$MANAGED_PYTHON" --seed "$RUNTIME_DIR"
fi
source "$RUNTIME_DIR/bin/activate"
# 명시한 .venv에만 설치한다. 노트북용 requirements는 기본 requirements도 포함한다.
"$UV_EXECUTABLE" pip install --python "$RUNTIME_PYTHON" -r "$PROJECT_ROOT/requirements-dev.txt"
"$UV_EXECUTABLE" pip check --python "$RUNTIME_PYTHON"
"$RUNTIME_PYTHON" -c 'import sys; import numpy, matplotlib, nbclient, ipykernel; print("Python:", sys.version.split()[0]); print("venv:", sys.prefix)'

printf '\n환경 준비 완료. 현재 터미널에서도 진입하려면:\n  source "%s/bin/activate"\n' "$RUNTIME_DIR"
if [[ "$SETUP_ONLY" -eq 0 ]]; then
    printf '\n가상환경 Python으로 전체 실험을 실행합니다.\n'
    exec "$RUNTIME_PYTHON" -m src "$@"
fi
