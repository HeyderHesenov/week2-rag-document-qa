"""Test dəstini işlədən müstəqil skript.

    python evals/run_eval.py

`python -m rag.cli eval` ilə eyni işi görür — məntiq `rag/evaluate.py`-dədir.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.evaluate import run_evaluation  # noqa: E402

if __name__ == "__main__":
    report = run_evaluation()
    raise SystemExit(0 if report.all_passed else 1)
