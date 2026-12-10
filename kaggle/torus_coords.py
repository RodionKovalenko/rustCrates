"""Torus coordinates of the output tokens (engine option `torus_head`, documentation section 12c).
Every token v gets three coordinates (k1, k2, k3), each one of 37 positions (37^3 = 50653 >= 50282 tokens), by a
balanced hierarchical clustering of the token embeddings of a trained engine model: k1 = one of 37 coarse clusters
(at most 37^2 tokens each), k2 = one of 37 sub-clusters (at most 37 tokens each), k3 = the place inside it.
Similar tokens share k1 (and k2), so the first two factors P(k1), P(k2 | k1) are easy to learn.
Output: little-endian u8 triples, one per token id (vocab x 3 bytes).
    python kaggle/torus_coords.py <model>/engine_lm.params src/neural_networks/tokenizers/torus_gptneox.bin <shards>
"""
import json
import os
import sys

import numpy as np

K = 37


def balanced_kmeans(x, k, cap, rng, iters=12):
    """Clusters the rows of x into k clusters of at most cap rows (greedy assignment by distance)."""
    n = len(x)
    assert n <= k * cap
    centers = x[rng.choice(n, size=k, replace=n < k)]
    label = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(-1) if n * k < 2_000_000 // 4 else (
            (x * x).sum(1)[:, None] - 2 * x @ centers.T + (centers * centers).sum(1)[None, :])
        order = np.argsort(d, axis=None, kind="stable")
        label[:] = -1
        count = np.zeros(k, dtype=np.int64)
        left = n
        for flat in order:
            i, j = divmod(int(flat), k)
            if label[i] < 0 and count[j] < cap:
                label[i] = j
                count[j] += 1
                left -= 1
                if left == 0:
                    break
        for j in range(k):
            members = x[label == j]
            if len(members):
                centers[j] = members.mean(0)
    return label


def fill(label, x, centers, free, k):
    """Puts the rows of x with label < 0 into the nearest cluster with free places (free[j] places left)."""
    todo = np.flatnonzero(label < 0)
    if len(todo) == 0:
        return label
    d = (x[todo] * x[todo]).sum(1)[:, None] - 2 * x[todo] @ centers.T + (centers * centers).sum(1)[None, :]
    for flat in np.argsort(d, axis=None, kind="stable"):
        i, j = divmod(int(flat), k)
        if label[todo[i]] < 0 and free[j] > 0:
            label[todo[i]] = j
            free[j] -= 1
    assert (label >= 0).all()
    return label


def cluster(x, seen, k, cap, rng):
    """Balanced clusters of at most cap rows: the seen rows (embeddings learned in training) are clustered evenly,
    the others (embeddings still near their random start) fill the free places of the nearest cluster."""
    n = len(x)
    label = np.full(n, -1, dtype=np.int64)
    s = np.flatnonzero(seen)
    if len(s) >= k:
        label[s] = balanced_kmeans(x[s], k, -(-len(s) // k), rng)
        centers = np.stack([x[s][label[s] == j].mean(0) for j in range(k)])
    else:
        centers = x[rng.choice(n, size=k, replace=n < k)]
    free = cap - np.bincount(label[label >= 0], minlength=k)
    return fill(label, x, centers, free, k)


def main():
    params_path, out_path = sys.argv[1], sys.argv[2]
    shard_dir = sys.argv[3] if len(sys.argv) > 3 else None
    with open(os.path.splitext(params_path)[0] + ".json") as f:
        config = json.load(f)
    vocab, width = config["vocab_size"], config["width"]
    raw = np.fromfile(params_path, dtype="<f4", count=2 * vocab * width)
    # Layout: embedding.re (vocab x w), then embedding.im (vocab x w).
    emb = np.concatenate([raw[: vocab * width].reshape(vocab, width), raw[vocab * width:].reshape(vocab, width)], axis=1)
    # Tokens seen often enough in the training data (token shards) have learned embeddings.
    counts = np.zeros(vocab, dtype=np.int64)
    if shard_dir:
        for name in sorted(os.listdir(shard_dir)):
            if name.startswith("train_") and name.endswith(".bin"):
                counts += np.bincount(np.fromfile(os.path.join(shard_dir, name), dtype="<u2"), minlength=vocab)[:vocab]
    seen = counts >= 100 if shard_dir else np.ones(vocab, dtype=bool)
    # Without the mean and the leading principal direction (mostly how often a token was seen), the clusters
    # follow meaning and form.
    emb = emb - emb[seen].mean(0)
    _, _, vt = np.linalg.svd(emb[np.flatnonzero(seen)[:: max(1, seen.sum() // 8192)]], full_matrices=False)
    emb = emb - (emb @ vt[:1].T) @ vt[:1]
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(0)
    coords = np.zeros((vocab, 3), dtype=np.uint8)
    k1 = cluster(emb, seen, K, K * K, rng)
    for a in range(K):
        idx = np.flatnonzero(k1 == a)
        k2 = cluster(emb[idx], seen[idx], K, K, rng)
        for b in range(K):
            sub = idx[k2 == b]
            # Within a cell: frequent tokens first.
            sub = sub[np.argsort(-counts[sub], kind="stable")]
            coords[sub, 0], coords[sub, 1], coords[sub, 2] = a, b, np.arange(len(sub))
    c64 = coords.astype(np.int64)
    flat = c64[:, 0] * K * K + c64[:, 1] * K + c64[:, 2]
    assert len(np.unique(flat)) == vocab and coords.max() < K
    coords.tofile(out_path)
    print(f"{vocab} tokens ({seen.sum()} seen >= 100 times) -> {out_path}")


if __name__ == "__main__":
    main()
