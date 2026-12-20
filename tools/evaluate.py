"""Local evaluation on competition dataset shards.

For each MLP in a shard (a parquet file in the organisers' dataset format, read
with tools/loader.py), runs one billed prediction under the per-MLP FLOP budget
and scores it with the grader's formula: the final-layer MSE against the
shard's stored Monte Carlo means, times the cost multiplier max(0.1, C/B),
where C is the FLOP count flopscope bills and B = 2**41. Prints one row per MLP
and the mean over the MLPs run, which is how the public score is formed.

Local wall times are printed for reference only. The grader's own timing caps
(wall time and residual Python time per MLP) depend on its hardware and load.

Usage:
    python tools/evaluate.py SHARD.parquet [--estimator PATH] [--limit N]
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

BUDGET = 2 ** 41


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Local evaluation on competition dataset shards.")
    ap.add_argument("shard")
    ap.add_argument("--estimator", default=os.path.join(here, "..", "solution", "estimator.py"))
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N MLPs of the shard")
    args = ap.parse_args()

    sys.path.insert(0, here)
    from loader import load_mlps

    warnings.filterwarnings("ignore")
    spec = importlib.util.spec_from_file_location("estimator", os.path.abspath(args.estimator))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    scores = []
    for i, rec in enumerate(load_mlps(args.shard, limit=args.limit)):
        ws = [np.asarray(w, dtype=np.float32) for w in rec["W"]]
        mlp = MLP(width=ws[0].shape[0], depth=len(ws), weights=ws, seed=0)
        t0 = time.perf_counter()
        with flops.BudgetContext(flop_budget=BUDGET, quiet=True) as ctx:
            out = np.asarray(mod.Estimator().predict(mlp, BUDGET), dtype=np.float64)
            billed = float(ctx.flops_used)
        wall = time.perf_counter() - t0
        mse = float(np.mean((out[-1] - rec["final"]) ** 2))
        mult = max(0.1, billed / BUDGET)
        scores.append(mse * mult)
        print(f"{i:3d} {rec['name']}: final-layer MSE {mse:.4e}, C/B {billed / BUDGET:.4f}, "
              f"score {mse * mult:.4e}, wall {wall:.1f} s")
    if scores:
        print(f"mean score over {len(scores)} MLPs: {np.mean(scores):.6e}")


if __name__ == "__main__":
    main()
