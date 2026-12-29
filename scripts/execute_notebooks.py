"""현재 Python 환경의 실제 Jupyter 커널로 노트북을 실행하고 출력을 저장한다."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / ".runtime"
for key, folder in {"MPLCONFIGDIR": "matplotlib", "JUPYTER_CONFIG_DIR": "jupyter_config",
                    "JUPYTER_DATA_DIR": "jupyter_data", "JUPYTER_RUNTIME_DIR": "jupyter_runtime",
                    "IPYTHONDIR": "ipython"}.items():
    target = RUNTIME / folder
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(target))

import nbformat
from nbclient import NotebookClient


def main():
    """오류 발생 시 중단하며 성공한 노트북만 출력 포함 상태로 저장한다."""
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(notebook, kernel_name="python3", timeout=180,
                                resources={"metadata": {"path": str(ROOT)}})
        client.km = client.create_kernel_manager()
        client.km.kernel_spec.argv[0] = sys.executable
        client.execute()
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(f"Executed {path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
