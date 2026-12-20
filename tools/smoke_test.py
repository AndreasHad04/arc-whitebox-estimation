"""Smoke test for the submitted estimator, no competition data needed.

Draws random MLPs of the competition's kind (Gaussian weights with variance
2/n, no biases, ReLU after every layer), runs Estimator().predict on each under
a flopscope budget context and prints the output shape, whether every value is
finite, the FLOPs flopscope billed, the cost multiplier max(0.1, C/B) and the
wall time. The default shape is the graded one, width 1024 and depth 16.

Usage:
    python tools/smoke_test.py [ESTIMATOR] [--shape WIDTHxDEPTH ...] [--seed N]
"""
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import flopscope as flops
from whestbench import MLP

BUDGET = 2 ** 41  # the grader's FLOP budget per MLP


def load_estimator(path):
    spec = importlib.util.spec_from_file_location("estimator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_mlp(width, depth, seed):
    rng = np.random.default_rng(seed)
    ws = [(rng.standard_normal((width, width)) * np.sqrt(2.0 / width)).astype(np.float32)
          for _ in range(depth)]
    return MLP(width=width, depth=depth, weights=ws, seed=seed)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Smoke test for the submitted estimator.")
    ap.add_argument("estimator", nargs="?", default=os.path.join(here, "..", "solution", "estimator.py"))
    ap.add_argument("--shape", action="append", help="WIDTHxDEPTH, repeatable (default 1024x16)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # flopscope warns about float64 promotion and lost symmetry tags on every run
    warnings.filterwarnings("ignore")
    mod = load_estimator(os.path.abspath(args.estimator))
    ok = True
    for shape in args.shape or ["1024x16"]:
        width, depth = (int(v) for v in shape.lower().split("x"))
        mlp = random_mlp(width, depth, args.seed)
        t0 = time.perf_counter()
        try:
            with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
                out = np.asarray(mod.Estimator().predict(mlp, BUDGET), dtype=np.float64)
                billed = int(ctx.flops_used)
        except Exception as exc:
            ok = False
            print(f"{width} x {depth}: FAIL {type(exc).__name__}: {str(exc)[:200]}")
            continue
        wall = time.perf_counter() - t0
        finite = bool(np.isfinite(out).all())
        good_shape = out.ndim == 2 and out.shape[1] == width
        ok = ok and finite and good_shape
        print(f"{width} x {depth}: output {out.shape}, finite {finite}, "
              f"billed {billed / 1e9:.2f} GFLOPs, C/B {billed / BUDGET:.4f}, "
              f"cost multiplier {max(0.1, billed / BUDGET):.4f}, wall {wall:.1f} s, "
              f"mean |output| {float(np.abs(out).mean()):.4f}")
    print("OK" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
