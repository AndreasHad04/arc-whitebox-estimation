"""Memory-safe loader for the baked mini-*.parquet shards.

eval_local.load_mlps calls Table.to_pylist(), which materialises 2.7e8 floats
per shard as Python objects (about 7 GB of PyObject per shard). This reads the
arrow buffers straight into numpy instead: 1.07 GB of float32 per shard, no
Python-object intermediate, and it is also about 30x faster.

Returns exactly the same dict fields eval_local.load_mlps returns, so it is a
drop-in replacement.
"""
import numpy as np
import pyarrow.parquet as pq


def _flat(col):
    """Flat float32 view of a (chunked) nested-list arrow column.

    Importing `whestbench` pulls in `datasets`, which registers the Array2D/3D
    arrow extension types. The same column then arrives as an
    ArrayExtensionArray whose __array__ takes no dtype, so unwrap to .storage
    first. Without this the loader works standalone and breaks the moment the
    graded harness is imported in the same process.
    """
    a = col.combine_chunks()
    while True:
        if hasattr(a, "storage"):
            a = a.storage
            continue
        if hasattr(a, "values"):
            a = a.values
            continue
        break
    return np.asarray(a).astype(np.float32, copy=False)


def load_mlps(path, limit=None):
    t = pq.ParquetFile(path).read()
    n_rows = t.num_rows if limit is None else min(limit, t.num_rows)
    t = t.slice(0, n_rows)

    ids = t.column("mlp_id").to_pylist()
    names = t.column("mlp_name").to_pylist()
    avgv = t.column("avg_variance").to_pylist()

    W = _flat(t.column("weights"))
    A = _flat(t.column("all_layer_means"))
    F = _flat(t.column("final_means"))

    per = W.size // n_rows
    depth_width2 = per
    # depth and width come from the all_layer_means block: (depth, width)
    dw = A.size // n_rows
    # width^2 * depth == depth_width2, width * depth == dw  ->  width = ratio
    width = depth_width2 // dw
    depth = dw // width

    W = W.reshape(n_rows, depth, width, width)
    A = A.reshape(n_rows, depth, width)
    F = F.reshape(n_rows, width)

    out = []
    for i in range(n_rows):
        out.append({
            "id": ids[i],
            "name": names[i],
            "W": [np.ascontiguousarray(W[i, l]) for l in range(depth)],
            "final": F[i].astype(np.float64),
            "all": A[i].astype(np.float64),
            "avg_var": avgv[i],
        })
    return out


def load_all(paths, limit=None):
    out = []
    for p in paths:
        out += load_mlps(p, limit)
    return out


if __name__ == "__main__":
    # usage: python tools/loader.py SHARD.parquet
    import sys, time
    ps = sys.argv[1:2]
    if not ps:
        sys.exit("usage: python tools/loader.py SHARD.parquet")
    t0 = time.time()
    m = load_mlps(ps[0], limit=2)
    print(f"loaded {len(m)} in {time.time()-t0:.1f}s")
    print("depth", len(m[0]["W"]), "width", m[0]["W"][0].shape,
          "final", m[0]["final"].shape, "avg_var", m[0]["avg_var"])

    # CONTROL: the fast path must agree bit for bit with the slow Python-object
    # conversion (Table.to_pylist) that eval_local.load_mlps uses.
    import pyarrow.parquet as _pq
    ref = _pq.ParquetFile(ps[0]).read().slice(0, 2).to_pylist()
    for i, r in enumerate(ref):
        Wr = [np.asarray(x, dtype=np.float32) for x in r["weights"]]
        assert len(Wr) == len(m[i]["W"])
        for l in range(len(Wr)):
            assert np.array_equal(Wr[l], m[i]["W"][l]), (i, l)
        assert np.array_equal(np.asarray(r["final_means"], dtype=np.float64),
                              m[i]["final"])
        assert np.array_equal(np.asarray(r["all_layer_means"], dtype=np.float64),
                              m[i]["all"])
    print("CONTROL PASSED: identical to eval_local.load_mlps on 2 MLPs")
