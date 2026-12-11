"""MLP encoder architectures and model registry for Superconductivity critical temperature."""
import os
import sys

_EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH_DIR = os.path.join(_EXP_ROOT, "Benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from tabular_fusion_core import build_tabular_models as build_sc_models, make_mlp
