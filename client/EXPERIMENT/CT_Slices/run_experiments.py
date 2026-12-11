"""Run clean RMSE and OOD AUROC benchmarks comparing MoNIG vs Dirichlet Fusion on CT Slices.

Usage (from EXPERIMENT/ in caves_venv):
    python CT_Slices/run_experiments.py
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_EXP_ROOT, "Benchmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset import load_ct_slices
from models import build_ct_models
from tabular_fusion_core import add_common_tabular_args, run_tabular_suite


def parse():
    ap = argparse.ArgumentParser(description="CT Slices: MoNIG vs Dirichlet Evidential Fusion")
    ap.add_argument("--csv", default=None, help="Optional path to slice_localization_data.csv")
    ap.add_argument("--out", default=os.path.join(_HERE, "outputs"))
    ap.add_argument("--patient-split", action="store_true", help="Split strictly by patientId instead of random slices")
    add_common_tabular_args(ap)
    return ap.parse_args()


def main():
    args = parse()
    run_tabular_suite("CT Slices (Relative Axial Location)", load_ct_slices, build_ct_models, args, args.out)


if __name__ == "__main__":
    main()
