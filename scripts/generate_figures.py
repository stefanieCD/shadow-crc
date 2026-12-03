#!/usr/bin/env python3
"""Rebuild Figures 1-5 from checked-in JSON. Does not load model weights."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fig_llm_cont import render_llm_and_cont
from fig_locked import render_locked_comparison, render_pareto_ablation
from fig_motivation import render_fig1_motivation, render_fig2_architecture


def main():
    paths = [
        render_fig1_motivation(),
        render_fig2_architecture(),
        render_locked_comparison(),
        render_pareto_ablation(),
        render_llm_and_cont(),
    ]
    expected = [
        "fig1_motivation.png",
        "fig2_architecture.png",
        "fig3_locked_comparison.png",
        "fig4_pareto_ablation.png",
        "fig5_llm_cont2d.png",
    ]
    for path, name in zip(paths, expected):
        if Path(path).name != name:
            raise SystemExit(f"expected {name}, wrote {path}")
        if not Path(path).is_file() or Path(path).stat().st_size < 1000:
            raise SystemExit(f"figure missing or empty: {path}")
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
