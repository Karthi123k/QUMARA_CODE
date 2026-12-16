"""Publication Figure & Statistical Table Generator Wrapper (Figures 3-10)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def regenerate_all_figures_and_tables() -> int:
    """Execute scripts/analyze_and_plot.py to regenerate statistical_analysis.json, CSVs, and Figs. 3-10."""
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "analyze_and_plot.py")], check=True)
    return res.returncode
