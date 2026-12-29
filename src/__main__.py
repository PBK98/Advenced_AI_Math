"""python -m src로 전체 실험을 실행한다."""

import argparse
import os
from pathlib import Path


def main():
    """프로젝트 내 캐시와 비대화형 그래프 설정 후 실험을 실행한다."""
    root = Path(__file__).resolve().parent.parent
    runtime = root / ".runtime"
    runtime.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(runtime / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    from .experiments import run_all

    parser = argparse.ArgumentParser(description="Run all NumPy AI math experiments")
    parser.add_argument("--output", type=Path, default=root / "outputs", help="output directory (default: project outputs/)")
    args = parser.parse_args()
    results = run_all(args.output)
    print(f"Completed: {args.output.resolve()}")
    print(f"Figures: {len(results['generated_figures'])}; numerical checks passed")
    print(f"Read: {(args.output / 'SUMMARY.md').resolve()}")


if __name__ == "__main__":
    main()
