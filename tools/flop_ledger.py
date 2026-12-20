"""Billed-FLOP ledger for one prediction of the estimator.

flopscope bills every array operation through one budget object. This tool
wraps that deduction so that each billed operation is charged to the innermost
function of the estimator file that issued it (with its line and op kind) and
to the outermost matrix-product kernel that contains it. Nothing the estimator
computes changes, so the ledger's total equals the billed FLOPs of a plain run.
It prints where the bill goes and can write the full per-line table as JSON.

The estimator's wall-time guard (K950T) is switched off here so that timing
cannot change which operations run.

Usage:
    python tools/flop_ledger.py [ESTIMATOR] [--seed N] [--parquet SHARD --index I] [--json OUT]
"""
import argparse
import collections
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import flopscope as flops
from flopscope import _budget
from whestbench import MLP

BUDGET = 2 ** 41
KERNELS = {"mm", "mm2", "_mm1", "_symmm", "_symb", "_bsm2", "_bsm_dfs", "_msm_top"}


def load_weights(args, here):
    if args.parquet:
        sys.path.insert(0, here)
        from loader import load_mlps
        ws = load_mlps(args.parquet, limit=args.index + 1)[args.index]["W"]
    else:
        rng = np.random.default_rng(args.seed)
        ws = [rng.standard_normal((1024, 1024)) * np.sqrt(2.0 / 1024) for _ in range(16)]
    return [np.asarray(w, dtype=np.float32) for w in ws]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Billed-FLOP ledger for one prediction.")
    ap.add_argument("estimator", nargs="?", default=os.path.join(here, "..", "solution", "estimator.py"))
    ap.add_argument("--seed", type=int, default=0, help="seed of the random 1024 x 16 MLP (ignored with --parquet)")
    ap.add_argument("--parquet", help="take the MLP from this dataset shard instead")
    ap.add_argument("--index", type=int, default=0, help="row of the shard")
    ap.add_argument("--json", help="write the full ledger to this file")
    args = ap.parse_args()

    os.environ["K950T"] = "0"
    warnings.filterwarnings("ignore")
    path = os.path.abspath(args.estimator)
    spec = importlib.util.spec_from_file_location("ledger_target", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(path) as fh:
        src = fh.read().splitlines()
    ws = load_weights(args, here)

    by_func_kind = collections.defaultdict(float)
    by_func = collections.defaultdict(float)
    by_line = collections.defaultdict(float)
    n_line = collections.defaultdict(int)
    by_entry = collections.defaultdict(float)
    by_kind = collections.defaultdict(float)
    n_kind = collections.defaultdict(int)

    budget_cls = next((c for c in vars(_budget).values() if isinstance(c, type) and "deduct" in vars(c)), None)
    assert budget_cls is not None, "flopscope's budget class was not found"
    original = budget_cls.deduct

    def deduct(self, op_name, **kw):
        before = self.flops_used
        result = original(self, op_name, **kw)
        cost = float(self.flops_used - before)
        frame = sys._getframe(1)
        inner = entry = None
        while frame is not None:
            if frame.f_code.co_filename == path:
                if inner is None:
                    inner = (frame.f_code.co_name, frame.f_lineno)
                if frame.f_code.co_name in KERNELS:
                    entry = frame.f_code.co_name
            frame = frame.f_back
        inner = inner or ("<outside>", 0)
        by_func_kind[(inner[0], op_name)] += cost
        by_func[inner[0]] += cost
        by_line[(inner[0], inner[1], op_name)] += cost
        n_line[(inner[0], inner[1], op_name)] += 1
        by_entry[entry or "<no kernel>"] += cost
        by_kind[op_name] += cost
        n_kind[op_name] += 1
        return result

    budget_cls.deduct = deduct
    try:
        # a generous budget, so the instrumented run can never stop early
        with flops.BudgetContext(flop_budget=2 ** 43, quiet=True) as ctx:
            mlp = MLP(width=ws[0].shape[0], depth=len(ws), weights=ws, seed=0)
            mod.Estimator().predict(mlp, 2 ** 43)
            total = float(ctx.flops_used)
    finally:
        budget_cls.deduct = original

    g = 1e9
    charged = sum(by_func.values())
    print(f"{path}: total {total / g:.3f} GFLOPs (C/B {total / BUDGET:.4f}), "
          f"charged {charged / g:.3f} G ({100 * charged / total:.2f}%)")
    print("\nby kernel entry (outermost matrix-product frame):")
    for name, v in sorted(by_entry.items(), key=lambda kv: -kv[1]):
        print(f"  {v / g:8.3f} G {100 * v / total:6.2f}%  {name}")
    print("\nby op kind:")
    for name, v in sorted(by_kind.items(), key=lambda kv: -kv[1])[:16]:
        print(f"  {v / g:8.3f} G {100 * v / total:6.2f}% {n_kind[name]:6d}  {name}")
    print("\nby innermost function (top 25), with its op kinds:")
    for func, v in sorted(by_func.items(), key=lambda kv: -kv[1])[:25]:
        kinds = sorted(((k, c) for (f, k), c in by_func_kind.items() if f == func), key=lambda kv: -kv[1])[:5]
        print(f"  {v / g:8.3f} G {100 * v / total:6.2f}%  {func:22s} " + ", ".join(f"{k} {c / g:.3f}" for k, c in kinds))
    print("\ntop 40 lines outside matrix products (function, line, op):")
    rows = sorted(((key, v) for key, v in by_line.items() if key[2] != "matmul"), key=lambda kv: -kv[1])[:40]
    for (func, line, kind), v in rows:
        print(f"  {v / g:7.3f} G {100 * v / total:5.2f}% {n_line[(func, line, kind)]:5d} {kind:12s} "
              f"{func}:L{line}  {src[line - 1].strip()[:90] if line else ''}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"total": total,
                       "by_line": {f"{a}:{b}:{c}": v for (a, b, c), v in by_line.items()},
                       "n_line": {f"{a}:{b}:{c}": v for (a, b, c), v in n_line.items()}}, fh)


if __name__ == "__main__":
    main()
