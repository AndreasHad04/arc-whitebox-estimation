# Estimating ReLU network means under a FLOP budget

My entry to the ARC White-Box Estimation Challenge 2026 (Phase 2), run by the Alignment Research Center on AIcrowd. It finished 7th of 308 entrants in the final private re-run. This repository holds the estimator file submitted as my primary pick, the tools used to measure and check it, and a link to the technical write-up.

## The task

Each test case is a random ReLU network: 16 layers of width 1024, Gaussian weights with variance 2/n, no biases, a ReLU after every layer and a standard Gaussian input. Given the weights, the estimator returns the expected value of every neuron at every layer, without sampling. Only the last layer is scored.

Every array operation the estimator performs is billed by flopscope, the organisers' FLOP-metering version of numpy, against a budget of B = 2^41 FLOPs per network. The score of one network is its final-layer mean squared error against the organisers' Monte Carlo truth, multiplied by max(0.1, C/B), where C is the billed FLOP count. A submission's score is the mean over 100 networks, and the public leaderboard shows the mean over 50 of them. Lower is better. The grader also caps each network's wall time and the Python time spent outside the meter, and a network that breaks a cap counts as failed.

## Result

Final rank 7 of 308 entrants. Prizes were decided by the final private re-run: every nominated submission was graded again on 500 fresh networks, and each entrant was ranked by their best nomination. Score prizes went to the top three (rank 3 scored 1.418655e-09). This entry did not win a prize.

| | submission | final private re-run, 500 fresh networks | public leaderboard, 50 networks |
|---|---|---|---|
| Pick A, `solution/estimator.py` in this repository | #337048 | 1.66402e-09, rank 7 of 308, all 500 networks completed | 1.6138413e-09 |
| Pick B, a variant that makes fewer calls to the metering server | #337054 | 1.72550e-09, all 500 networks completed | 1.6811251e-09 |
| Best public score, not nominated | #336939 | not re-run | 1.609967e-09, public rank 6 |

## Approach

The starting point is the organisers' factorized K=3 cumulant chain. It carries each layer's means, covariance and a compressed store of third cumulants through the network, using moment formulas for the ReLU in place of sampling. The work on top of it went three ways.

**Accuracy.** Corrections to the chain's closures, each measured by switching it off alone in the final file with nothing refitted (which can overstate a part's value), on 160 generated networks that no fit used. Switched off, the kurtosis bound multiplies the final-layer MSE by 1.15954, the fourth-cumulant feed written into the stored third-cumulant legs by 1.10765, the (2,1) read formed in input space by 1.04308, the mean term in the regenerated fourth-cumulant core by 1.01502, the ageing schedule of the third-cumulant store by 1.01356 and the corrected birth coefficients of new blocks by 1.01321. Small learned corrections, 840 coefficients in all, are fitted by one ridge regression through the chain's linearised mean propagation P_t = diag(Phi(a_t)) W_t^T, against the final-layer error that is scored rather than each layer's own error.

**Cost.** Every large matrix product runs a Strassen-Winograd recursion written in place for flopscope's billing rule (6.86% cheaper on a 1024 x 1024 x 1024 product than with concatenated operand stacks), plus the 48-product and rank-40 schemes from PLinOpt. Older third-cumulant content is kept as coefficients on a shared basis of rank 256. That store is most of the bill (89% at the final measurement), and the write-up's cost section takes it apart.

**Running on a shared grader.** Wall time on the grader varies with its load. The estimator watches its own clock and its Python time outside the meter, and when a network runs late it drops its most wall-expensive refinements first. The grader's live reading of that Python time was unavailable inside a prediction, so the estimator measures it itself. Both picks completed all 500 networks of the final private re-run with no fallback score, and a local stress grid of slowed-down grader conditions over both picks found no failed network.

## Repository layout

- `solution/estimator.py`: the file submitted as #337048, byte for byte (sha256 `9b969eddcd221a96272a5db0a15282368bd6cd78b464da7f83d5c32bbbe87bac`). One self-contained file of 6,204 lines with its fitted tables embedded, importing only flopscope, whestbench and the standard library. Its comments keep the experiment labels (K numbers) used during development, and most switches read an environment variable of the same name, with the submitted values as defaults.
- `tools/smoke_test.py`: runs the estimator on random networks of the graded shape and prints the billed FLOPs, the cost multiplier and the wall time. No data needed.
- `tools/evaluate.py`: scores the estimator on a dataset shard with the grader's formula.
- `tools/flop_ledger.py`: charges every billed operation of one prediction to the function, line and matrix-product kernel that issued it, which is how the cost side was taken apart.
- `tools/check_imports.py`: checks a submission file's imports against a file the grader accepted, because the grader refuses a file with a disallowed import even in code that never runs.
- `tools/loader.py`: reads the organisers' parquet shards straight from Arrow buffers into numpy, about 30 times faster than converting them to Python objects and without the memory that conversion takes.
- `THIRD_PARTY_NOTICES.md`: licence notices for the code this builds on.

## Running it

Needs Python 3.10 or newer with numpy and pyarrow, plus the challenge packages `whestbench` and `flopscope`, installed as the starter kit describes (https://github.com/AIcrowd/whest-starterkit). Tested with whestbench 0.16.2 and flopscope 0.12.3.

```
python tools/smoke_test.py                  # one random 1024 x 16 network, no data needed
python tools/smoke_test.py --shape 256x32   # another shape
python tools/evaluate.py SHARD.parquet --limit 5
python tools/flop_ledger.py --json ledger.json
python tools/check_imports.py solution/estimator.py
```

On a laptop CPU the smoke test takes about a minute for the 1024 x 16 network and bills 266.92 GFLOPs (C/B 0.1214).

## Write-up

The technical write-up is public on the AIcrowd forum: https://discourse.aicrowd.com/t/18292. It runs to 64 pages (a three-page overview, then 16 pages of main text and appendices A to I) and covers the error-propagation analysis behind the corrections, the cost accounting, the method for running on a shared grader and what did not work, with numbers.

## Credits

The chain is the Alignment Research Center's factorized K=3 cumulant propagation (mlp_cumulant_propagation, MIT). Several parts follow ideas other competitors published: from 504aldo, the compressed third-cumulant store, the regenerated fourth-cumulant core, the shared subspace and the online per-network lambda, and from marius_binner, the young tier's fourth-cumulant star terms and the fold of the (3,1) slice into the read. The write-up's table "What is ours" gives every credit with its measured value. Licence notices are in `THIRD_PARTY_NOTICES.md`.

During the challenge I also reported FLOP-metering bugs in flopscope and sent fixes, 11 of which were merged on 15 October 2026 (https://github.com/AIcrowd/flopscope).
