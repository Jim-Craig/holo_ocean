"""Run clean RMSE and OOD AUROC benchmarks comparing MoNIG vs Dirichlet Fusion on Superconductivity.

Usage (from EXPERIMENT/ in caves_venv):
    python Superconductivity/run_experiments.py
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_EXP_ROOT, "Benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset import load_superconductivity
from models import build_sc_models
from tabular_fusion_core import add_common_tabular_args, run_tabular_suite


def parse():
    ap = argparse.ArgumentParser(description="Superconductivity: MoNIG vs Dirichlet Evidential Fusion")
    ap.add_argument("--data-dir", default=None, help="Optional path to superconductivty+data folder")
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs"))
    add_common_tabular_args(ap)
    return ap.parse_args()


def main():
    args = parse()
    run_tabular_suite("Superconductivity (Critical Temp)", load_superconductivity, build_sc_models, args, args.out)


if __name__ == "__main__":
    main()
