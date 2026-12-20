# Third-party notices

## Alignment Research Center: mlp_cumulant_propagation (MIT License)

`solution/estimator.py` builds on the organisers' public reference implementation of factored K=3 cumulant propagation, https://github.com/alignment-research-center/mlp_cumulant_propagation, whose factored K=3 propagation it extends. The file carries that project's licence notice in its header (lines 1 to 29), unchanged from the submitted file. The licence text, as it appears there:

```
MIT License

Copyright (c) 2026 Alignment Research Center

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## AIcrowd challenge starter kit (MIT License, Copyright (c) 2026 AIcrowd)

The estimator implements the `BaseEstimator` interface of the challenge starter kit, as its header states. The interface and the `MLP` class are imported at run time from the `whestbench` package (by `solution/estimator.py` and by the scripts in `tools/`). No starter-kit source file is included in this repository.

## Ideas credited, no code included

The header of `solution/estimator.py` credits two ideas to 504aldo (whest-p2-cumulant-k3, MIT, AIcrowd forum topic 18218), with no code reused: the regenerated fourth-cumulant core G_off = lambda_l C_off and the per-network adaptive lambda. The write-up (https://discourse.aicrowd.com/t/18292) lists every further idea taken from other competitors' public work. No file from their repositories is part of this one.

## Runtime dependencies (not included)

`flopscope` and `whestbench` (the challenge packages from AIcrowd), `numpy` and `pyarrow`. Each keeps its own licence.
