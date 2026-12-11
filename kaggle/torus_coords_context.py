"""Output places of the hybrid torus output (engine options `torus_head` + `torus_frequent`, documentation 12c).
The F most frequent tokens get their own class in the first output factor (predicted directly, like a softmax);
every other token gets torus coordinates (k1, k2, k3), each one of K positions (K^3 >= V - F), and is predicted as
P(class F + k1) P(k2 | k1) P(k3 | k1, k2).
Unlike torus_coords.py the clustering needs no trained model: tokens are similar when they appear in similar
contexts (distribution of the previous and of the next token, as positive PMI), the criterion of class-based
language models (Brown clustering). Features: PPMI over the C most frequent context tokens, left and right,
reduced to D dimensions; then a balanced hierarchical k-means (k1 coarse, k2 fine, k3 = the place, frequent first).
Output: per token id a little-endian u16 class of the first factor (< F: frequent token, else F + k1), then u8 k2,
u8 k3 (vocab x 4 bytes).
    python kaggle/torus_coords_context.py <shard folder> src/neural_networks/tokenizers/torus_gptneox_f2048.bin [F]
"""
import os
import sys

import numpy as np

from torus_coords import balanced_kmeans, fill

VOCAB = 50282
CONTEXTS = 1024
DIMS = 96
SEEN = 20


def torus_k(n):
    k = int(round(n ** (1 / 3)))
    while k ** 3 < n:
        k += 1
    while k > 1 and (k - 1) ** 3 >= n:
        k -= 1
    return k


def cluster(x, seen, k, cap, rng):
    """Balanced clusters of at most cap rows; seen rows are clustered evenly, the others fill the free places."""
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
    shard_dir, out_path = sys.argv[1], sys.argv[2]
    frequent = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    files = sorted(os.path.join(shard_dir, n) for n in os.listdir(shard_dir) if n.startswith("train_") and n.endswith(".bin"))
    counts = np.zeros(VOCAB, dtype=np.int64)
    for f in files:
        counts += np.bincount(np.fromfile(f, dtype="<u2"), minlength=VOCAB)[:VOCAB]
    rank = np.argsort(-counts, kind="stable")
    # Context columns: the C most frequent tokens, plus one column for all others.
    column = np.full(VOCAB, CONTEXTS, dtype=np.int64)
    column[rank[:CONTEXTS]] = np.arange(CONTEXTS)
    left = np.zeros(VOCAB * (CONTEXTS + 1), dtype=np.int64)
    right = np.zeros_like(left)
    for f in files:
        t = np.fromfile(f, dtype="<u2").astype(np.int64)
        left += np.bincount(t[1:] * (CONTEXTS + 1) + column[t[:-1]], minlength=len(left))
        right += np.bincount(t[:-1] * (CONTEXTS + 1) + column[t[1:]], minlength=len(right))
    feats = []
    for m in (left, right):
        m = m.reshape(VOCAB, CONTEXTS + 1)[:, :CONTEXTS].astype(np.float64)
        total = m.sum()
        pmi = np.log(np.maximum(m * total, 1e-300) / np.maximum(m.sum(1, keepdims=True) * m.sum(0, keepdims=True), 1e-300))
        feats.append(np.where(m > 0, np.maximum(pmi, 0.0), 0.0).astype(np.float32))
    x = np.concatenate(feats, axis=1)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    seen = counts >= SEEN
    # Leading directions of the seen rows (eigenvectors of the Gram matrix), then unit rows.
    gram = x[seen].T.astype(np.float64) @ x[seen].astype(np.float64)
    _, vecs = np.linalg.eigh(gram)
    x = x @ vecs[:, ::-1][:, :DIMS].astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    out = np.zeros((VOCAB, 4), dtype=np.uint8)
    first = np.zeros(VOCAB, dtype=np.int64)
    first[rank[:frequent]] = np.arange(frequent)
    rare = np.sort(rank[frequent:])
    k = torus_k(len(rare))
    rng = np.random.default_rng(0)
    xr, sr = x[rare], seen[rare]
    k1 = cluster(xr, sr, k, k * k, rng)
    k2 = np.zeros(len(rare), dtype=np.int64)
    k3 = np.zeros(len(rare), dtype=np.int64)
    for a in range(k):
        idx = np.flatnonzero(k1 == a)
        sub = cluster(xr[idx], sr[idx], k, k, rng)
        for b in range(k):
            cell = idx[sub == b]
            cell = cell[np.argsort(-counts[rare[cell]], kind="stable")]
            k2[cell], k3[cell] = b, np.arange(len(cell))
    first[rare] = frequent + k1
    out[:, 0], out[:, 1] = first & 0xFF, first >> 8
    out[rare, 2], out[rare, 3] = k2, k3
    key = first.copy()
    key[rare] = frequent + k1 * k * k + k2 * k + k3
    assert len(np.unique(key)) == VOCAB and k3.max() < k and k2.max() < k
    out.tofile(out_path)
    covered = counts[rank[:frequent]].sum() / counts.sum()
    print(f"{VOCAB} tokens: {frequent} frequent ({covered:.1%} of the text), {len(rare)} on a {k}^3 torus "
          f"({sr.sum()} of them seen >= {SEEN} times) -> {out_path}")
    # A look at the clusters: the most frequent members of the first k1 groups.
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(os.path.dirname(out_path), "gtp_neox_tokenizer.json"))
        for a in range(6):
            members = rare[k1 == a]
            members = members[np.argsort(-counts[members])][:12]
            print(f"  k1={a}:", " | ".join(tok.decode([int(m)]) for m in members))
    except Exception as e:  # noqa: BLE001 - the preview is optional
        print("  (no preview:", e, ")")


if __name__ == "__main__":
    main()
