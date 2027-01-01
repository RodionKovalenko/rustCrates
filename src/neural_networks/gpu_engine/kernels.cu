// CUDA kernels of the engine (compiled at run time with NVRTC). Every kernel computes exactly what the operation
// of the same name in cpu.rs computes; layouts are described in backend.rs. Offsets and sizes are in floats.

typedef long long i64;

// NVRTC compiles without the math headers: -infinity from its bit pattern.
#define NEG_INF __int_as_float(0xff800000)

#define ROWS_PER_BLOCK_THREADS 256

__device__ __forceinline__ float sigmoid_f(float t) {
    if (t >= 0.0f) return 1.0f / (1.0f + expf(-t));
    float e = expf(t);
    return e / (1.0f + e);
}
__device__ __forceinline__ float silu_f(float t) { return t * sigmoid_f(t); }
__device__ __forceinline__ float silu_d(float t) { float s = sigmoid_f(t); return s * (1.0f + t * (1.0f - s)); }

// Sum over the threads of a block (blockDim.x a power of two <= 1024); every thread gets the result.
__device__ float block_sum(float v, float* shared) {
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    unsigned warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? shared[threadIdx.x] : 0.0f;
    if (warp == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    v = shared[0];
    __syncthreads();
    return v;
}

__device__ float block_max(float v, float* shared) {
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    unsigned warps = (blockDim.x + 31) >> 5;
    v = threadIdx.x < warps ? shared[threadIdx.x] : NEG_INF;
    if (warp == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    v = shared[0];
    __syncthreads();
    return v;
}

#define GRID_STRIDE(i, n) for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (i64)blockDim.x * gridDim.x)

extern "C" __global__ void fill(float* buf, i64 off, i64 n, float value) {
    GRID_STRIDE(i, n) buf[off + i] = value;
}

extern "C" __global__ void copy(const float* src, i64 src_off, float* dst, i64 dst_off, i64 n) {
    GRID_STRIDE(i, n) dst[dst_off + i] = src[src_off + i];
}

extern "C" __global__ void axpy(float alpha, const float* src, float* dst, i64 n) {
    GRID_STRIDE(i, n) dst[i] += alpha * src[i];
}

extern "C" __global__ void scale(float* buf, i64 n, float alpha) {
    GRID_STRIDE(i, n) buf[i] *= alpha;
}

// Partial sums of squares per block (summed on the host in f64); counts non-finite values.
extern "C" __global__ void sum_squares(const float* buf, i64 n, float* partial, int* non_finite) {
    __shared__ float shared[32];
    float acc = 0.0f;
    int bad = 0;
    GRID_STRIDE(i, n) {
        float v = buf[i];
        if (!isfinite(v)) bad = 1;
        acc += v * v;
    }
    float total = block_sum(acc, shared);
    if (threadIdx.x == 0) partial[blockIdx.x] = total;
    if (bad) atomicOr(non_finite, 1);
}

// f32 -> f16 (round to nearest), stored as 16-bit integers.
extern "C" __global__ void to_half(const float* src, i64 src_off, unsigned short* dst, i64 n) {
    GRID_STRIDE(i, n) {
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(src[src_off + i]));
        dst[i] = h;
    }
}

// out (2k x 2n) = [[Wr, Wi], [-Wi, Wr]]
extern "C" __global__ void build_block(const float* params, i64 re_off, i64 im_off, i64 k, i64 n, float* out) {
    GRID_STRIDE(idx, 4 * k * n) {
        i64 row = idx / (2 * n), col = idx % (2 * n);
        i64 src = (row % k) * n + (col % n);
        bool top = row < k, left = col < n;
        float r = params[re_off + src], im = params[im_off + src];
        out[idx] = top ? (left ? r : im) : (left ? -im : r);
    }
}

// grads[re] += G11 + G22, grads[im] += G12 - G21
extern "C" __global__ void fold_block_grad(const float* g, i64 k, i64 n, float* grads, i64 re_off, i64 im_off) {
    GRID_STRIDE(idx, k * n) {
        i64 row = idx / n, j = idx % n;
        float g11 = g[row * 2 * n + j], g12 = g[row * 2 * n + n + j];
        float g21 = g[(k + row) * 2 * n + j], g22 = g[(k + row) * 2 * n + n + j];
        grads[re_off + idx] += g11 + g22;
        grads[im_off + idx] += g12 - g21;
    }
}

extern "C" __global__ void add_row_vector(float* y, i64 rows, i64 cols, const float* params, i64 off) {
    GRID_STRIDE(idx, rows * cols) y[idx] += params[off + idx % cols];
}

// grads[off + j] += sum_r dy[r, j]: one thread per column (columns are contiguous, so warps read coalesced).
extern "C" __global__ void column_sums(const float* dy, i64 rows, i64 cols, float* grads, i64 off) {
    GRID_STRIDE(j, cols) {
        double acc = 0.0;
        for (i64 r = 0; r < rows; r++) acc += dy[r * cols + j];
        grads[off + j] += (float)acc;
    }
}

// One block per planar row.
extern "C" __global__ void layer_norm(const float* x, i64 w, float eps, int center, const float* params, i64 gamma_off, i64 beta_off, float* y, float* stats) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    const float* xr = x + r * 2 * w;
    float sr = 0.0f, si = 0.0f;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) { sr += xr[j]; si += xr[w + j]; }
    float mre = block_sum(sr, shared) / w, mim = block_sum(si, shared) / w;
    if (!center) { mre = 0.0f; mim = 0.0f; }
    float v = 0.0f;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
        float dr = xr[j] - mre, di = xr[w + j] - mim;
        v += dr * dr + di * di;
    }
    float rstd = rsqrtf(block_sum(v, shared) / w + eps);
    const float* gamma = params + gamma_off;
    const float* beta = params + beta_off;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
        float hr = (xr[j] - mre) * rstd, hi = (xr[w + j] - mim) * rstd;
        float gr = gamma[j], gi = gamma[w + j];
        y[r * 2 * w + j] = hr * gr - hi * gi + beta[j];
        y[r * 2 * w + w + j] = hr * gi + hi * gr + beta[w + j];
    }
    if (threadIdx.x == 0) { stats[3 * r] = mre; stats[3 * r + 1] = mim; stats[3 * r + 2] = rstd; }
}

// One block per row: writes dx and the row's gamma / beta gradient contributions (rows x 4w, summed afterwards).
extern "C" __global__ void layer_norm_backward(const float* x, const float* stats, const float* dy, i64 w, int center, const float* params, i64 gamma_off, float* dx, float* row_grads) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    const float* xr = x + r * 2 * w;
    const float* g = dy + r * 2 * w;
    const float* gamma = params + gamma_off;
    float mre = stats[3 * r], mim = stats[3 * r + 1], rstd = stats[3 * r + 2];
    float ur_sum = 0.0f, ui_sum = 0.0f, s = 0.0f;
    float* rg = row_grads + r * 4 * w;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
        float gr = g[j], gi = g[w + j], gmr = gamma[j], gmi = gamma[w + j];
        float ur = gr * gmr + gi * gmi, ui = gi * gmr - gr * gmi;
        float hr = (xr[j] - mre) * rstd, hi = (xr[w + j] - mim) * rstd;
        ur_sum += ur; ui_sum += ui; s += ur * hr + ui * hi;
        rg[j] = gr * hr + gi * hi;
        rg[w + j] = gi * hr - gr * hi;
        rg[2 * w + j] = gr;
        rg[3 * w + j] = gi;
    }
    float ure_mean = block_sum(ur_sum, shared) / w, uim_mean = block_sum(ui_sum, shared) / w;
    if (!center) { ure_mean = 0.0f; uim_mean = 0.0f; }
    float c = block_sum(s, shared) / w;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
        float gr = g[j], gi = g[w + j], gmr = gamma[j], gmi = gamma[w + j];
        float ur = gr * gmr + gi * gmi, ui = gi * gmr - gr * gmi;
        float hr = (xr[j] - mre) * rstd, hi = (xr[w + j] - mim) * rstd;
        dx[r * 2 * w + j] = (ur - ure_mean - hr * c) * rstd;
        dx[r * 2 * w + w + j] = (ui - uim_mean - hi * c) * rstd;
    }
}

__device__ __forceinline__ void rope_cos_sin(i64 position, i64 i, i64 head_dim, float rope_base, int clamp, float* c, float* s) {
    double theta = (double)position / pow((double)rope_base, 2.0 * (double)i / (double)head_dim);
    if (clamp) theta = fmin(fmax(theta, -1.0), 1.0);
    *c = (float)cos(theta);
    *s = (float)sin(theta);
}

// One thread per (row, head, pair, part).
extern "C" __global__ void rope_to_heads(const float* src, i64 src_ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 heads, i64 head_dim, float rope_base, int clamp, float* dst) {
    i64 pairs = head_dim / 2;
    GRID_STRIDE(idx, rows * heads * pairs * 2) {
        i64 part = idx % 2, i = (idx / 2) % pairs, h = (idx / (2 * pairs)) % heads, r = idx / (2 * pairs * heads);
        float c, s;
        rope_cos_sin(r % seq_len, i, head_dim, rope_base, clamp, &c, &s);
        i64 off = part == 0 ? re_off : im_off;
        float e = src[r * src_ld + off + h * head_dim + 2 * i], o = src[r * src_ld + off + h * head_dim + 2 * i + 1];
        i64 base = r * 2 * heads * head_dim + h * 2 * head_dim + part * head_dim + 2 * i;
        dst[base] = e * c - o * s;
        dst[base + 1] = e * s + o * c;
    }
}

extern "C" __global__ void rope_from_heads(const float* src, i64 rows, i64 seq_len, i64 heads, i64 head_dim, float rope_base, int clamp, float* dst, i64 dst_ld, i64 re_off, i64 im_off) {
    i64 pairs = head_dim / 2;
    GRID_STRIDE(idx, rows * heads * pairs * 2) {
        i64 part = idx % 2, i = (idx / 2) % pairs, h = (idx / (2 * pairs)) % heads, r = idx / (2 * pairs * heads);
        float c, s;
        rope_cos_sin(r % seq_len, i, head_dim, rope_base, clamp, &c, &s);
        i64 base = r * 2 * heads * head_dim + h * 2 * head_dim + part * head_dim + 2 * i;
        float e = src[base], o = src[base + 1];
        i64 off = part == 0 ? re_off : im_off;
        dst[r * dst_ld + off + h * head_dim + 2 * i] = e * c + o * s;
        dst[r * dst_ld + off + h * head_dim + 2 * i + 1] = -e * s + o * c;
    }
}

// One block per score row.
extern "C" __global__ void softmax_window(float* s, i64 t, i64 window) {
    __shared__ float shared[32];
    i64 row = blockIdx.x, i = row % t;
    i64 first = i > window ? i - window : 0;
    float* v = s + row * t;
    float m = NEG_INF;
    for (i64 j = first + threadIdx.x; j <= i; j += blockDim.x) m = fmaxf(m, v[j]);
    m = block_max(m, shared);
    float sum = 0.0f;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) {
        float e = (j >= first && j <= i) ? expf(v[j] - m) : 0.0f;
        v[j] = e;
        sum += e;
    }
    sum = block_sum(sum, shared);
    float inv = 1.0f / sum;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) v[j] *= inv;
}

// Band attention: one block per row of n = 2 chunk scores; column jj is key ks + jj, ks = (max(i / chunk, 1) - 1) chunk.
extern "C" __global__ void softmax_band(float* s, i64 n, i64 t, i64 chunk, i64 window) {
    __shared__ float shared[32];
    i64 row = blockIdx.x, i = row % t;
    i64 c = i / chunk;
    i64 ks = (c > 1 ? c - 1 : 0) * chunk;
    float* v = s + row * n;
    float m = NEG_INF;
    for (i64 jj = threadIdx.x; jj < n; jj += blockDim.x) {
        i64 j = ks + jj;
        if (j <= i && j + window >= i) m = fmaxf(m, v[jj]);
    }
    m = block_max(m, shared);
    float sum = 0.0f;
    for (i64 jj = threadIdx.x; jj < n; jj += blockDim.x) {
        i64 j = ks + jj;
        float e = (j <= i && j + window >= i) ? expf(v[jj] - m) : 0.0f;
        v[jj] = e;
        sum += e;
    }
    sum = block_sum(sum, shared);
    float inv = 1.0f / sum;
    for (i64 jj = threadIdx.x; jj < n; jj += blockDim.x) v[jj] *= inv;
}

extern "C" __global__ void softmax_window_backward(const float* p, float* dp, i64 t) {
    __shared__ float shared[32];
    i64 row = blockIdx.x;
    const float* pr = p + row * t;
    float* d = dp + row * t;
    float dot = 0.0f;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) dot += pr[j] * d[j];
    dot = block_sum(dot, shared);
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) d[j] = pr[j] * (d[j] - dot);
}

// Hedgehog weights: one block per score row; A / (Σ_window A + eps) inside the causal window, 0 outside.
extern "C" __global__ void normalize_window(float* s, i64 t, i64 window, float eps, float* sums) {
    __shared__ float shared[32];
    i64 row = blockIdx.x, i = row % t;
    i64 first = i > window ? i - window : 0;
    float* v = s + row * t;
    float sum = 0.0f;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) {
        float e = (j >= first && j <= i) ? v[j] : 0.0f;
        v[j] = e;
        sum += e;
    }
    sum = block_sum(sum, shared) + eps;
    float inv = 1.0f / sum;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) v[j] *= inv;
    if (threadIdx.x == 0) sums[row] = sum;
}

extern "C" __global__ void normalize_window_backward(const float* p, const float* sums, float* dp, i64 t, i64 window) {
    __shared__ float shared[32];
    i64 row = blockIdx.x, i = row % t;
    i64 first = i > window ? i - window : 0;
    const float* pr = p + row * t;
    float* d = dp + row * t;
    float dot = 0.0f;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) dot += pr[j] * d[j];
    dot = block_sum(dot, shared);
    float inv = 1.0f / sums[row];
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) d[j] = (j >= first && j <= i) ? (d[j] - dot) * inv : 0.0f;
}

// Distillation loss of attention weights: one block per row; KL(p || a + floor) over the causal window and
// d_a = -scale p / (a + floor) (0 outside the window).
extern "C" __global__ void attention_distill(const float* p, const float* a, i64 t, i64 window, float scale, float floor_value, float* d_a, float* row_loss) {
    __shared__ float shared[32];
    i64 row = blockIdx.x, i = row % t;
    i64 first = i > window ? i - window : 0;
    const float* pr = p + row * t;
    const float* ar = a + row * t;
    float* d = d_a + row * t;
    float loss = 0.0f;
    for (i64 j = threadIdx.x; j < t; j += blockDim.x) {
        float g = 0.0f;
        if (j >= first && j <= i && pr[j] > 0.0f) {
            float student = ar[j] + floor_value;
            loss += pr[j] * logf(pr[j] / student);
            g = -scale * pr[j] / student;
        }
        d[j] = g;
    }
    loss = block_sum(loss, shared);
    if (threadIdx.x == 0) row_loss[row] = loss;
}

// Hedgehog feature map: one thread per (row·head, half); phi = softmax(±u) over the 2hd entries of u.
extern "C" __global__ void hedgehog_features(const float* u, i64 rows_heads, i64 hd, float* phi) {
    GRID_STRIDE(idx, rows_heads * 2) {
        i64 rh = idx / 2, n = 2 * hd;
        float sign = (idx % 2 == 0) ? 1.0f : -1.0f;
        const float* x = u + rh * n;
        float* out = phi + rh * 2 * n + (idx % 2) * n;
        float m = NEG_INF;
        for (i64 k = 0; k < n; k++) m = fmaxf(m, sign * x[k]);
        float sum = 0.0f;
        for (i64 k = 0; k < n; k++) { float e = expf(sign * x[k] - m); out[k] = e; sum += e; }
        float inv = 1.0f / sum;
        for (i64 k = 0; k < n; k++) out[k] *= inv;
    }
}

// One thread per (row·head, entry k of u): du_k = p+_k (g+_k - <p+, g+>) - p-_k (g-_k - <p-, g->).
extern "C" __global__ void hedgehog_features_backward(const float* phi, const float* d_phi, i64 rows_heads, i64 hd, float* d_u) {
    i64 n = 2 * hd;
    GRID_STRIDE(idx, rows_heads * n) {
        i64 rh = idx / n, k = idx % n;
        const float* p = phi + rh * 2 * n;
        const float* g = d_phi + rh * 2 * n;
        float dot_pos = 0.0f, dot_neg = 0.0f;
        for (i64 q = 0; q < n; q++) { dot_pos += p[q] * g[q]; dot_neg += p[n + q] * g[n + q]; }
        d_u[idx] = p[k] * (g[k] - dot_pos) - p[n + k] * (g[n + k] - dot_neg);
    }
}

extern "C" __global__ void attention_residual(const float* x, const float* att, i64 rows, i64 w, float beta, float* y) {
    GRID_STRIDE(idx, rows * 2 * w) {
        i64 r = idx / (2 * w), j = idx % (2 * w);
        y[idx] = x[idx] + (j < w ? beta * att[r * w + j] : 0.0f);
    }
}

extern "C" __global__ void real_part_scaled(const float* dy, i64 rows, i64 w, float beta, float* out) {
    GRID_STRIDE(idx, rows * w) out[idx] = beta * dy[(idx / w) * 2 * w + idx % w];
}

extern "C" __global__ void gated(const float* h, i64 rows, i64 hidden, float* g) {
    GRID_STRIDE(idx, rows * hidden) {
        i64 r = idx / hidden, j = idx % hidden;
        const float* hr = h + r * 4 * hidden;
        float ar = hr[j], br = hr[hidden + j], ai = hr[2 * hidden + j], bi = hr[3 * hidden + j];
        float sr = silu_f(br), si = silu_f(bi);
        g[r * 2 * hidden + j] = ar * sr - ai * si;
        g[r * 2 * hidden + hidden + j] = ar * si + ai * sr;
    }
}

extern "C" __global__ void gated_backward(const float* h, const float* dg, i64 rows, i64 hidden, float* dh) {
    GRID_STRIDE(idx, rows * hidden) {
        i64 r = idx / hidden, j = idx % hidden;
        const float* hr = h + r * 4 * hidden;
        float ar = hr[j], br = hr[hidden + j], ai = hr[2 * hidden + j], bi = hr[3 * hidden + j];
        float gre = dg[r * 2 * hidden + j], gim = dg[r * 2 * hidden + hidden + j];
        float sr = silu_f(br), si = silu_f(bi);
        float* d = dh + r * 4 * hidden;
        d[j] = gre * sr + gim * si;
        d[2 * hidden + j] = gim * sr - gre * si;
        float ur = gre * ar + gim * ai, ui = gim * ar - gre * ai;
        d[hidden + j] = ur * silu_d(br);
        d[3 * hidden + j] = ui * silu_d(bi);
    }
}

extern "C" __global__ void leaky_residual(const float* o, const float* x, i64 rows, i64 w, float beta, float slope, float* y) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w;
        i64 re = r * 2 * w + j, im = re + w;
        float f = o[re] > 0.0f ? beta : beta * slope;
        y[re] = x[re] + f * o[re];
        y[im] = x[im] + f * o[im];
    }
}

extern "C" __global__ void leaky_residual_backward(const float* o, const float* dy, i64 rows, i64 w, float beta, float slope, float* d_o) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w;
        i64 re = r * 2 * w + j, im = re + w;
        float f = o[re] > 0.0f ? beta : beta * slope;
        d_o[re] = f * dy[re];
        d_o[im] = f * dy[im];
    }
}

// One block per row: loss of the row to row_loss[r], logits replaced by scale * (softmax - onehot); a target of
// 0xFFFFFFFF (IGNORE_TARGET) gives loss 0 and a zero row.
extern "C" __global__ void cross_entropy(float* logits, i64 vocab, const unsigned int* targets, i64 t_off, float scale, float* row_loss) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    float* l = logits + r * vocab;
    unsigned int raw_target = targets[t_off + r];
    if (raw_target == 0xFFFFFFFFu) {
        // Ignored position (IGNORE_TARGET): no loss, no gradient.
        for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) l[j] = 0.0f;
        if (threadIdx.x == 0) row_loss[r] = 0.0f;
        return;
    }
    i64 target = raw_target;
    float m = NEG_INF;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) m = fmaxf(m, l[j]);
    m = block_max(m, shared);
    float sum = 0.0f;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) sum += expf(l[j] - m);
    sum = block_sum(sum, shared);
    float target_logit = l[target];
    __syncthreads();
    float inv = 1.0f / sum;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) l[j] = expf(l[j] - m) * inv * scale;
    __syncthreads();
    if (threadIdx.x == 0) {
        l[target] -= scale;
        row_loss[r] = logf(sum) - (target_logit - m);
    }
}

// Distillation: logits <- scale (p - alpha onehot - (1 - alpha) q), p = softmax(logits), q = softmax(teacher);
// row_loss = cross-entropy of the target under p.
extern "C" __global__ void distill_cross_entropy(float* logits, const float* teacher, i64 vocab, const unsigned int* targets, i64 t_off, float scale, float alpha, float* row_loss) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    float* l = logits + r * vocab;
    const float* tl = teacher + r * vocab;
    unsigned int raw_target = targets[t_off + r];
    if (raw_target == 0xFFFFFFFFu) {
        for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) l[j] = 0.0f;
        if (threadIdx.x == 0) row_loss[r] = 0.0f;
        return;
    }
    i64 target = raw_target;
    float m = NEG_INF, tm = NEG_INF;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) { m = fmaxf(m, l[j]); tm = fmaxf(tm, tl[j]); }
    m = block_max(m, shared);
    tm = block_max(tm, shared);
    float sum = 0.0f, tsum = 0.0f;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) { sum += expf(l[j] - m); tsum += expf(tl[j] - tm); }
    sum = block_sum(sum, shared);
    tsum = block_sum(tsum, shared);
    float target_logit = l[target];
    __syncthreads();
    float inv = 1.0f / sum, tinv = (1.0f - alpha) / tsum;
    for (i64 j = threadIdx.x; j < vocab; j += blockDim.x) l[j] = (expf(l[j] - m) * inv - expf(tl[j] - tm) * tinv) * scale;
    __syncthreads();
    if (threadIdx.x == 0) {
        l[target] -= alpha * scale;
        row_loss[r] = logf(sum) - (target_logit - m);
    }
}

extern "C" __global__ void embed(const float* params, i64 re_off, i64 im_off, const unsigned int* ids, i64 ids_off, i64 rows, i64 w, float* out) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w;
        i64 id = ids[ids_off + r];
        out[r * 2 * w + j] = params[re_off + id * w + j];
        out[r * 2 * w + w + j] = params[im_off + id * w + j];
    }
}

extern "C" __global__ void embed_backward(const float* dx, const unsigned int* ids, i64 ids_off, i64 rows, i64 w, float* grads, i64 re_off, i64 im_off) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w;
        i64 id = ids[ids_off + r];
        atomicAdd(grads + re_off + id * w + j, dx[r * 2 * w + j]);
        atomicAdd(grads + im_off + id * w + j, dx[r * 2 * w + w + j]);
    }
}

extern "C" __global__ void adamw(float* params, const float* grads, float* m, float* v, i64 n, float lr, float beta1, float beta2, float eps, float weight_decay, float grad_scale, float c1, float c2) {
    GRID_STRIDE(i, n) {
        float g = grads[i] * grad_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        float p = params[i] * (1.0f - lr * weight_decay);
        params[i] = p - lr * (mi / c1) / (sqrtf(vi / c2) + eps);
    }
}

// ── Real model ──────────────────────────────────────────────────────────────

// One block per row: y = x * rstd * gamma, stats[r] = rstd = 1 / sqrt(mean(x^2) + eps).
extern "C" __global__ void rms_norm(const float* x, i64 w, float eps, const float* params, i64 gamma_off, float* y, float* stats) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    const float* xr = x + r * w;
    float s = 0.0f;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) s += xr[j] * xr[j];
    float rstd = rsqrtf(block_sum(s, shared) / w + eps);
    const float* gamma = params + gamma_off;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) y[r * w + j] = xr[j] * rstd * gamma[j];
    if (threadIdx.x == 0) stats[r] = rstd;
}

// One block per row: dx = rstd * gamma * dy - x * rstd^3 / w * sum(dy * gamma * x); row_grads = dy * x * rstd.
extern "C" __global__ void rms_norm_backward(const float* x, const float* stats, const float* dy, i64 w, const float* params, i64 gamma_off, float* dx, float* row_grads) {
    __shared__ float shared[32];
    i64 r = blockIdx.x;
    const float* xr = x + r * w;
    const float* g = dy + r * w;
    const float* gamma = params + gamma_off;
    float rstd = stats[r];
    float s = 0.0f;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
        s += g[j] * gamma[j] * xr[j];
        row_grads[r * w + j] = g[j] * xr[j] * rstd;
    }
    float c = block_sum(s, shared) * rstd * rstd * rstd / w;
    for (i64 j = threadIdx.x; j < w; j += blockDim.x) dx[r * w + j] = rstd * gamma[j] * g[j] - xr[j] * c;
}

extern "C" __global__ void swiglu(const float* h, i64 rows, i64 hidden, float* g) {
    GRID_STRIDE(idx, rows * hidden) {
        i64 r = idx / hidden, j = idx % hidden;
        g[idx] = silu_f(h[r * 2 * hidden + j]) * h[r * 2 * hidden + hidden + j];
    }
}

extern "C" __global__ void swiglu_backward(const float* h, const float* dg, i64 rows, i64 hidden, float* dh) {
    GRID_STRIDE(idx, rows * hidden) {
        i64 r = idx / hidden, j = idx % hidden;
        float a = h[r * 2 * hidden + j], b = h[r * 2 * hidden + hidden + j], g = dg[idx];
        dh[r * 2 * hidden + j] = g * b * silu_d(a);
        dh[r * 2 * hidden + hidden + j] = g * silu_f(a);
    }
}

// One thread per (row, head, pair).
extern "C" __global__ void rope_rows(const float* src, i64 src_ld, i64 src_off, i64 rows, i64 seq_len, i64 heads, i64 head_dim, float rope_base, int clamp, float sign, float* dst, i64 dst_ld, i64 dst_off) {
    i64 pairs = head_dim / 2;
    GRID_STRIDE(idx, rows * heads * pairs) {
        i64 i = idx % pairs, h = (idx / pairs) % heads, r = idx / (pairs * heads);
        float c, s;
        rope_cos_sin(r % seq_len, i, head_dim, rope_base, clamp, &c, &s);
        s *= sign;
        float e = src[r * src_ld + src_off + h * head_dim + 2 * i], o = src[r * src_ld + src_off + h * head_dim + 2 * i + 1];
        dst[r * dst_ld + dst_off + h * head_dim + 2 * i] = e * c - o * s;
        dst[r * dst_ld + dst_off + h * head_dim + 2 * i + 1] = e * s + o * c;
    }
}

// ── Wavelet mixer: causal dilated complex convolution (dilation 2^s per scale) ──

// Scale gate 2 sigmoid(a[r, s]) of the selective mixer (1 without gates).
__device__ __forceinline__ float gate_at(const float* gates, i64 gate_ld, int has_gates, i64 r, i64 s) {
    return has_gates ? 2.0f * sigmoid_f(gates[r * gate_ld + s]) : 1.0f;
}

// One thread per (row, channel).
extern "C" __global__ void wavelet_conv(const float* v, i64 ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 w, const float* params, i64 taps_re, i64 taps_im, i64 scales, i64 taps, const float* gates, i64 gate_ld, int has_gates, float* z) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w, t = r % seq_len;
        float ar = 0.0f, ai = 0.0f;
        for (i64 s = 0; s < scales; s++) {
            float pr = 0.0f, pi = 0.0f;
            for (i64 k = 0; k < taps; k++) {
                i64 lag = k << s;
                if (lag > t) break;
                i64 src = (r - lag) * ld, c = (s * taps + k) * w + j;
                float cr = params[taps_re + c], ci = params[taps_im + c];
                float vr = v[src + re_off + j], vi = v[src + im_off + j];
                pr += cr * vr - ci * vi;
                pi += cr * vi + ci * vr;
            }
            float g = gate_at(gates, gate_ld, has_gates, r, s);
            ar += g * pr;
            ai += g * pi;
        }
        z[r * ld + re_off + j] = ar;
        z[r * ld + im_off + j] = ai;
    }
}

extern "C" __global__ void wavelet_conv_backward_input(const float* dz, i64 ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 w, const float* params, i64 taps_re, i64 taps_im, i64 scales, i64 taps, const float* gates, i64 gate_ld, int has_gates, float* dv) {
    GRID_STRIDE(idx, rows * w) {
        i64 r = idx / w, j = idx % w, t = r % seq_len;
        float ar = 0.0f, ai = 0.0f;
        for (i64 s = 0; s < scales; s++) {
            for (i64 k = 0; k < taps; k++) {
                i64 lag = k << s;
                if (t + lag >= seq_len) break;
                i64 src = (r + lag) * ld, c = (s * taps + k) * w + j;
                float g = gate_at(gates, gate_ld, has_gates, r + lag, s);
                float cr = params[taps_re + c], ci = params[taps_im + c];
                float gr = g * dz[src + re_off + j], gi = g * dz[src + im_off + j];
                ar += gr * cr + gi * ci;
                ai += gi * cr - gr * ci;
            }
        }
        dv[r * ld + re_off + j] = ar;
        dv[r * ld + im_off + j] = ai;
    }
}

// Grid (scales * taps * ceil(w / blockDim), row chunks): a thread per channel j (coalesced reads along j) sums its
// chunk of rows and adds the result atomically.
extern "C" __global__ void wavelet_conv_backward_taps(const float* dz, const float* v, i64 ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 w, i64 taps, i64 rows_per_chunk, const float* gates, i64 gate_ld, int has_gates, float* grads, i64 taps_re, i64 taps_im) {
    i64 blocks_per_tap = (w + blockDim.x - 1) / blockDim.x;
    i64 tap = blockIdx.x / blocks_per_tap;
    i64 j = (blockIdx.x % blocks_per_tap) * blockDim.x + threadIdx.x;
    if (j >= w) return;
    i64 s = tap / taps, k = tap % taps, lag = k << s;
    i64 r0 = (i64)blockIdx.y * rows_per_chunk, r1 = r0 + rows_per_chunk < rows ? r0 + rows_per_chunk : rows;
    float ar = 0.0f, ai = 0.0f;
    for (i64 r = r0; r < r1; r++) {
        if (r % seq_len < lag) continue;
        float g = gate_at(gates, gate_ld, has_gates, r, s);
        float gr = g * dz[r * ld + re_off + j], gi = g * dz[r * ld + im_off + j];
        float vr = v[(r - lag) * ld + re_off + j], vi = v[(r - lag) * ld + im_off + j];
        ar += gr * vr + gi * vi;
        ai += gi * vr - gr * vi;
    }
    atomicAdd(grads + taps_re + tap * w + j, ar);
    atomicAdd(grads + taps_im + tap * w + j, ai);
}

// One block per row: for every scale s, d_gates[r, s] = g'(a) sum_j Re(dz conj(y_s)), y_s = sum_k c[s, k] v[r - k 2^s].
extern "C" __global__ void wavelet_conv_backward_gates(const float* dz, const float* v, i64 ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 w, const float* params, i64 taps_re, i64 taps_im, i64 scales, i64 taps, const float* gates, i64 gate_ld, float* d_gates) {
    __shared__ float shared[32];
    i64 r = blockIdx.x, t = r % seq_len;
    for (i64 s = 0; s < scales; s++) {
        float dot = 0.0f;
        for (i64 j = threadIdx.x; j < w; j += blockDim.x) {
            float yr = 0.0f, yi = 0.0f;
            for (i64 k = 0; k < taps; k++) {
                i64 lag = k << s;
                if (lag > t) break;
                i64 src = (r - lag) * ld, c = (s * taps + k) * w + j;
                float cr = params[taps_re + c], ci = params[taps_im + c];
                float vr = v[src + re_off + j], vi = v[src + im_off + j];
                yr += cr * vr - ci * vi;
                yi += cr * vi + ci * vr;
            }
            dot += dz[r * ld + re_off + j] * yr + dz[r * ld + im_off + j] * yi;
        }
        float total = block_sum(dot, shared);
        if (threadIdx.x == 0) {
            float g = gate_at(gates, gate_ld, 1, r, s);
            d_gates[r * gate_ld + s] = total * g * (1.0f - 0.5f * g);
        }
    }
}

// ── QK norm and value phase ──

// One block per (row, head) b: y = c_h x / rms(x) over the head's hd complex values (head-planar [re | im]).
extern "C" __global__ void head_norm(const float* x, i64 heads, i64 hd, float eps, const float* params, i64 scale_off, int has_scale, float* y, float* stats) {
    __shared__ float shared[32];
    i64 b = blockIdx.x, h = b % heads;
    const float* xb = x + b * 2 * hd;
    float v = 0.0f;
    for (i64 j = threadIdx.x; j < 2 * hd; j += blockDim.x) v += xb[j] * xb[j];
    float rstd = rsqrtf(block_sum(v, shared) / hd + eps);
    float cr = has_scale ? params[scale_off + h] : 1.0f, ci = has_scale ? params[scale_off + heads + h] : 0.0f;
    for (i64 j = threadIdx.x; j < hd; j += blockDim.x) {
        float nr = xb[j] * rstd, ni = xb[hd + j] * rstd;
        y[b * 2 * hd + j] = cr * nr - ci * ni;
        y[b * 2 * hd + hd + j] = cr * ni + ci * nr;
    }
    if (threadIdx.x == 0) stats[b] = rstd;
}

// One block per (row, head): dx = (dn - n sum(dn . n) / hd) rstd with dn = conj(c) dy; the scale gradient
// sum dy conj(n) of the block goes to row_grads[row * 2 heads + h] (re) and [.. + heads + h] (im).
extern "C" __global__ void head_norm_backward(const float* x, const float* stats, const float* dy, i64 heads, i64 hd, const float* params, i64 scale_off, int has_scale, float* dx, float* row_grads) {
    __shared__ float shared[32];
    i64 b = blockIdx.x, h = b % heads, r = b / heads;
    const float* xb = x + b * 2 * hd;
    const float* g = dy + b * 2 * hd;
    float rstd = stats[b];
    float cr = has_scale ? params[scale_off + h] : 1.0f, ci = has_scale ? params[scale_off + heads + h] : 0.0f;
    float s = 0.0f, ar = 0.0f, ai = 0.0f;
    for (i64 j = threadIdx.x; j < hd; j += blockDim.x) {
        float gr = g[j], gi = g[hd + j];
        float dnr = gr * cr + gi * ci, dni = gi * cr - gr * ci;
        float nr = xb[j] * rstd, ni = xb[hd + j] * rstd;
        s += dnr * nr + dni * ni;
        ar += gr * nr + gi * ni;
        ai += gi * nr - gr * ni;
    }
    float c = block_sum(s, shared) / hd;
    float sum_r = block_sum(ar, shared), sum_i = block_sum(ai, shared);
    for (i64 j = threadIdx.x; j < hd; j += blockDim.x) {
        float gr = g[j], gi = g[hd + j];
        float dnr = gr * cr + gi * ci, dni = gi * cr - gr * ci;
        float nr = xb[j] * rstd, ni = xb[hd + j] * rstd;
        dx[b * 2 * hd + j] = (dnr - nr * c) * rstd;
        dx[b * 2 * hd + hd + j] = (dni - ni * c) * rstd;
    }
    if (threadIdx.x == 0 && has_scale) {
        row_grads[r * 2 * heads + h] = sum_r;
        row_grads[r * 2 * heads + heads + h] = sum_i;
    }
}

// One thread per (row, head, channel j): multiplies by exp(i sign position base^(-j / hd)), in place.
extern "C" __global__ void phase_rotate(float* buf, i64 ld, i64 re_off, i64 im_off, i64 rows, i64 seq_len, i64 heads, i64 hd, float base, float sign) {
    GRID_STRIDE(idx, rows * heads * hd) {
        i64 j = idx % hd, h = (idx / hd) % heads, r = idx / (hd * heads);
        double a = (double)sign * (double)(r % seq_len) * pow((double)base, -(double)j / (double)hd);
        float c = (float)cos(a), sn = (float)sin(a);
        i64 col = h * hd + j;
        float vr = buf[r * ld + re_off + col], vi = buf[r * ld + im_off + col];
        buf[r * ld + re_off + col] = vr * c - vi * sn;
        buf[r * ld + im_off + col] = vr * sn + vi * c;
    }
}

// ── Bayes recurrence (complex linear attention with forgetting), chunk-parallel ──
// S_t[m, j] = λ_m S_{t-1}[m, j] + φk_t[m] v_t[j],  N_t[j] = Σ_m conj(φq_t[m]) S_t[m, j].
// The sequence is cut into chunks of `chunk` positions. Forward: (1) every chunk scans from a zero state (local N,
// end state U_c), (2) the chunk-start states S0_c are carried over the chunks (S0_{c+1} = λ^{L_c} S0_c + U_c), (3)
// every chunk adds the contribution of its start state, conj(φq_t) λ^{τ+1} S0_c. Backward mirrors it with the adjoint
// R_t = conj(λ) R_{t+1} + dN_t φq_t: (1) local sums D_c = Σ_τ conj(λ)^τ dN φq, (2) the adjoint G_c at the start of the
// next chunk is carried backwards, (3) every chunk walks its steps backwards from R = G_c, recomputing its states from
// S0_c with checkpoints every BAYES_SUB steps. Block kernels: one block per (sequence·head, chunk), one thread per
// value channel j (blockDim = hd <= BAYES_MAX), features of a step in shared memory (thread m: feature m).
// Chunk-state buffers are laid out [(seq·head, chunk), m, j] complex interleaved, so a warp reads consecutive j.

#define BAYES_MAX 128
#define BAYES_SUB 8
#define BAYES_ST(bh, c, m, j) (((((bh) * chunks + (c)) * hd + (m)) * hd + (j)) * 2)

// Sum over the lanes of a warp that holds n = min(blockDim, 32) threads (n a power of two or 32).
__device__ __forceinline__ float bayes_warp_sum(float v, unsigned mask, int n) {
    for (int o = 16; o > 0; o >>= 1)
        if (o < n) v += __shfl_xor_sync(mask, v, o);
    return v;
}

__device__ __forceinline__ void bayes_lambda(const float* params, i64 decay_off, i64 w, i64 c, float* lr, float* li) {
    float r = sigmoid_f(params[decay_off + c]), b = params[decay_off + w + c];
    *lr = r * cosf(b);
    *li = r * sinf(b);
}

// λ^L in polar form (r^L, L·b).
__device__ __forceinline__ void bayes_lambda_pow(const float* params, i64 decay_off, i64 w, i64 c, float len, float* pr, float* pi) {
    float r = sigmoid_f(params[decay_off + c]), b = params[decay_off + w + c];
    float mag = expf(len * logf(r)), ang = len * b;
    *pr = mag * cosf(ang);
    *pi = mag * sinf(ang);
}

__device__ __forceinline__ i64 bayes_end(i64 c, i64 chunk, i64 seq_len) {
    i64 e = (c + 1) * chunk;
    return e < seq_len ? e : seq_len;
}

// (1) Local scans: out = local N, ends[c] = local end state U_c.
extern "C" __global__ void bayes_fwd_local(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, float* out, float* ends) {
    __shared__ float qr_s[BAYES_MAX], qi_s[BAYES_MAX], kr_s[BAYES_MAX], ki_s[BAYES_MAX], lr_s[BAYES_MAX], li_s[BAYES_MAX];
    i64 chunks = (seq_len + chunk - 1) / chunk;
    i64 bh = blockIdx.x / chunks, c = blockIdx.x % chunks, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr_s[j], &li_s[j]);
    float sr[BAYES_MAX], si[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { sr[m] = 0.0f; si[m] = 0.0f; }
    for (i64 t = c * chunk, end = bayes_end(c, chunk, seq_len); t < end; t++) {
        i64 r = s * seq_len + t;
        __syncthreads();
        float tq = theta[r * ld + h * hd + j], tk = theta[r * ld + w + h * hd + j];
        qr_s[j] = cosf(tq); qi_s[j] = sinf(tq); kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
        __syncthreads();
        float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
        float nr = 0.0f, ni = 0.0f;
        for (i64 m = 0; m < hd; m++) {
            float a = lr_s[m] * sr[m] - li_s[m] * si[m] + kr_s[m] * vr - ki_s[m] * vi;
            float b = lr_s[m] * si[m] + li_s[m] * sr[m] + kr_s[m] * vi + ki_s[m] * vr;
            sr[m] = a; si[m] = b;
            nr += qr_s[m] * a + qi_s[m] * b;
            ni += qr_s[m] * b - qi_s[m] * a;
        }
        out[r * ld + h * hd + j] = nr;
        out[r * ld + 2 * w + h * hd + j] = ni;
    }
    for (i64 m = 0; m < hd; m++) { i64 o = BAYES_ST(bh, c, m, j); ends[o] = sr[m]; ends[o + 1] = si[m]; }
}

// (2) One thread per state element (seq·head, m, j): states[c] = S0_c, S0_{c+1} = λ^{L_c} S0_c + U_c.
extern "C" __global__ void bayes_fwd_carry(i64 n_bh, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* ends, float* states) {
    i64 chunks = (seq_len + chunk - 1) / chunk, w = heads * hd;
    GRID_STRIDE(idx, n_bh * hd * hd) {
        i64 bh = idx / (hd * hd), m = (idx / hd) % hd, j = idx % hd, col = (bh % heads) * hd + m;
        float sr = 0.0f, si = 0.0f;
        for (i64 c = 0; c < chunks; c++) {
            i64 o = BAYES_ST(bh, c, m, j);
            states[o] = sr; states[o + 1] = si;
            float pr, pi;
            bayes_lambda_pow(params, decay_off, w, col, (float)(bayes_end(c, chunk, seq_len) - c * chunk), &pr, &pi);
            float nr = pr * sr - pi * si + ends[o], ni = pr * si + pi * sr + ends[o + 1];
            sr = nr; si = ni;
        }
    }
}

// (3) out_t += Σ_m conj(φq_t[m]) λ_m^{τ+1} S0_c[m, j]  (chunk 0 starts from zero).
extern "C" __global__ void bayes_fwd_start(const float* theta, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* states, float* out) {
    __shared__ float ar_s[BAYES_MAX], ai_s[BAYES_MAX];
    i64 chunks = (seq_len + chunk - 1) / chunk;
    i64 bh = blockIdx.x / chunks, c = blockIdx.x % chunks, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    if (c == 0) return;
    float lr, li;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr, &li);
    float pr = lr, pi = li;
    for (i64 t = c * chunk, end = bayes_end(c, chunk, seq_len); t < end; t++) {
        i64 r = s * seq_len + t;
        float tq = theta[r * ld + h * hd + j], qr = cosf(tq), qi = sinf(tq);
        __syncthreads();
        ar_s[j] = qr * pr + qi * pi; ai_s[j] = qr * pi - qi * pr;
        __syncthreads();
        float nr = 0.0f, ni = 0.0f;
        for (i64 m = 0; m < hd; m++) {
            i64 o = BAYES_ST(bh, c, m, j);
            float sr = states[o], si = states[o + 1];
            nr += ar_s[m] * sr - ai_s[m] * si;
            ni += ar_s[m] * si + ai_s[m] * sr;
        }
        out[r * ld + h * hd + j] += nr;
        out[r * ld + 2 * w + h * hd + j] += ni;
        float npr = pr * lr - pi * li, npi = pr * li + pi * lr;
        pr = npr; pi = npi;
    }
}

// Backward (1): dbuf[c] = D_c = Σ_τ conj(λ_m)^τ dN_t[j] φq_t[m].
extern "C" __global__ void bayes_bwd_local(const float* theta, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* d_out, float* dbuf) {
    __shared__ float ar_s[BAYES_MAX], ai_s[BAYES_MAX];
    i64 chunks = (seq_len + chunk - 1) / chunk;
    i64 bh = blockIdx.x / chunks, c = blockIdx.x % chunks, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    float lr, li;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr, &li);
    float pr = 1.0f, pi = 0.0f;
    float dr[BAYES_MAX], di[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { dr[m] = 0.0f; di[m] = 0.0f; }
    for (i64 t = c * chunk, end = bayes_end(c, chunk, seq_len); t < end; t++) {
        i64 r = s * seq_len + t;
        float tq = theta[r * ld + h * hd + j], qr = cosf(tq), qi = sinf(tq);
        __syncthreads();
        ar_s[j] = qr * pr - qi * pi; ai_s[j] = qr * pi + qi * pr;
        __syncthreads();
        float gr = d_out[r * ld + h * hd + j], gi = d_out[r * ld + 2 * w + h * hd + j];
        for (i64 m = 0; m < hd; m++) {
            dr[m] += gr * ar_s[m] - gi * ai_s[m];
            di[m] += gr * ai_s[m] + gi * ar_s[m];
        }
        float npr = pr * lr + pi * li, npi = pi * lr - pr * li;
        pr = npr; pi = npi;
    }
    for (i64 m = 0; m < hd; m++) { i64 o = BAYES_ST(bh, c, m, j); dbuf[o] = dr[m]; dbuf[o + 1] = di[m]; }
}

// Backward (2): per state element, from the last chunk: dbuf[c] = G_c (adjoint at the start of chunk c + 1),
// G_{c-1} = D_c + conj(λ^{L_c}) G_c.
extern "C" __global__ void bayes_bwd_carry(i64 n_bh, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, float* dbuf) {
    i64 chunks = (seq_len + chunk - 1) / chunk, w = heads * hd;
    GRID_STRIDE(idx, n_bh * hd * hd) {
        i64 bh = idx / (hd * hd), m = (idx / hd) % hd, j = idx % hd, col = (bh % heads) * hd + m;
        float gr = 0.0f, gi = 0.0f;
        for (i64 c = chunks - 1; c >= 0; c--) {
            i64 o = BAYES_ST(bh, c, m, j);
            float dr = dbuf[o], di = dbuf[o + 1];
            dbuf[o] = gr; dbuf[o + 1] = gi;
            float pr, pi;
            bayes_lambda_pow(params, decay_off, w, col, (float)(bayes_end(c, chunk, seq_len) - c * chunk), &pr, &pi);
            float ngr = pr * gr + pi * gi + dr, ngi = pr * gi - pi * gr + di;
            gr = ngr; gi = ngi;
        }
    }
}

// Backward (3): per chunk, the steps backwards from R = G_c with the states recomputed from S0_c. scratch holds
// G (from bayes_bwd_carry) at 0, the checkpoints at ck_off ([chunk block][sub-chunk][m][j]) and the states of the
// current sub-chunk at sub_off ([chunk block][step][m][j]).
extern "C" __global__ void bayes_bwd_chunks(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* d_out, const float* states, float* scratch, i64 ck_off, i64 sub_off, float* d_theta, float* d_v, float* grads) {
    __shared__ float qr_s[BAYES_MAX], qi_s[BAYES_MAX], kr_s[BAYES_MAX], ki_s[BAYES_MAX], lr_s[BAYES_MAX], li_s[BAYES_MAX];
    // Per-warp partial sums of dφq, dφk (re, im) per feature, summed by thread m after each step.
    __shared__ float part[4][BAYES_MAX / 32][BAYES_MAX];
    i64 chunks = (seq_len + chunk - 1) / chunk, nsub = (chunk + BAYES_SUB - 1) / BAYES_SUB;
    i64 bh = blockIdx.x / chunks, c = blockIdx.x % chunks, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    int lanes = blockDim.x < 32 ? blockDim.x : 32, warp = threadIdx.x / 32, warps = (blockDim.x + 31) / 32;
    unsigned mask = lanes == 32 ? 0xffffffffu : ((1u << lanes) - 1u);
    bool lead = (threadIdx.x % 32) == 0;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr_s[j], &li_s[j]);
    float* ck = scratch + ck_off + (bh * chunks + c) * nsub * hd * hd * 2;
    float* sb = scratch + sub_off + (bh * chunks + c) * BAYES_SUB * hd * hd * 2;
#define BAYES_AT(base, k, m) ((base) + (((k) * hd + (m)) * hd + j) * 2)
    i64 start = c * chunk, end = bayes_end(c, chunk, seq_len);
    float sr[BAYES_MAX], si[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { i64 o = BAYES_ST(bh, c, m, j); sr[m] = states[o]; si[m] = states[o + 1]; }
    // Checkpoint the state before every sub-chunk.
    for (i64 t = start; t < end; t++) {
        if ((t - start) % BAYES_SUB == 0)
            for (i64 m = 0; m < hd; m++) { float* p = BAYES_AT(ck, (t - start) / BAYES_SUB, m); p[0] = sr[m]; p[1] = si[m]; }
        i64 r = s * seq_len + t;
        __syncthreads();
        float tk = theta[r * ld + w + h * hd + j];
        kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
        __syncthreads();
        float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
        for (i64 m = 0; m < hd; m++) {
            float a = lr_s[m] * sr[m] - li_s[m] * si[m] + kr_s[m] * vr - ki_s[m] * vi;
            float b = lr_s[m] * si[m] + li_s[m] * sr[m] + kr_s[m] * vi + ki_s[m] * vr;
            sr[m] = a; si[m] = b;
        }
    }
    float rr[BAYES_MAX], ri[BAYES_MAX], dlr[BAYES_MAX], dli[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { i64 o = BAYES_ST(bh, c, m, j); rr[m] = scratch[o]; ri[m] = scratch[o + 1]; dlr[m] = 0.0f; dli[m] = 0.0f; }
    for (i64 k = (end - start - 1) / BAYES_SUB; k >= 0; k--) {
        i64 t0 = start + k * BAYES_SUB, t1 = t0 + BAYES_SUB < end ? t0 + BAYES_SUB : end;
        for (i64 m = 0; m < hd; m++) { const float* p = BAYES_AT(ck, k, m); sr[m] = p[0]; si[m] = p[1]; }
        for (i64 t = t0; t < t1; t++) {
            i64 r = s * seq_len + t;
            __syncthreads();
            float tk = theta[r * ld + w + h * hd + j];
            kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
            __syncthreads();
            float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
            for (i64 m = 0; m < hd; m++) {
                float a = lr_s[m] * sr[m] - li_s[m] * si[m] + kr_s[m] * vr - ki_s[m] * vi;
                float b = lr_s[m] * si[m] + li_s[m] * sr[m] + kr_s[m] * vi + ki_s[m] * vr;
                sr[m] = a; si[m] = b;
                float* p = BAYES_AT(sb, t - t0, m); p[0] = a; p[1] = b;
            }
        }
        for (i64 t = t1 - 1; t >= t0; t--) {
            i64 r = s * seq_len + t;
            __syncthreads();
            float tq = theta[r * ld + h * hd + j], tk = theta[r * ld + w + h * hd + j];
            qr_s[j] = cosf(tq); qi_s[j] = sinf(tq); kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
            __syncthreads();
            float gr = d_out[r * ld + h * hd + j], gi = d_out[r * ld + 2 * w + h * hd + j];
            float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
            float dvr = 0.0f, dvi = 0.0f;
            for (i64 m = 0; m < hd; m++) {
                float nr = lr_s[m] * rr[m] + li_s[m] * ri[m] + gr * qr_s[m] - gi * qi_s[m];
                float ni = lr_s[m] * ri[m] - li_s[m] * rr[m] + gr * qi_s[m] + gi * qr_s[m];
                rr[m] = nr; ri[m] = ni;
                const float* cur = BAYES_AT(sb, t - t0, m);
                const float* prev = t > t0 ? BAYES_AT(sb, t - t0 - 1, m) : BAYES_AT(ck, k, m);
                float csr = cur[0], csi = cur[1], pr = prev[0], pi = prev[1];
                float a0 = bayes_warp_sum(gr * csr + gi * csi, mask, lanes);
                float a1 = bayes_warp_sum(gr * csi - gi * csr, mask, lanes);
                float a2 = bayes_warp_sum(nr * vr + ni * vi, mask, lanes);
                float a3 = bayes_warp_sum(ni * vr - nr * vi, mask, lanes);
                if (lead) { part[0][warp][m] = a0; part[1][warp][m] = a1; part[2][warp][m] = a2; part[3][warp][m] = a3; }
                dvr += nr * kr_s[m] + ni * ki_s[m];
                dvi += ni * kr_s[m] - nr * ki_s[m];
                dlr[m] += nr * pr + ni * pi;
                dli[m] += ni * pr - nr * pi;
            }
            d_v[r * ld + h * hd + j] = dvr;
            d_v[r * ld + 2 * w + h * hd + j] = dvi;
            __syncthreads();
            float dqr = 0.0f, dqi = 0.0f, dkr = 0.0f, dki = 0.0f;
            for (int q = 0; q < warps; q++) { dqr += part[0][q][j]; dqi += part[1][q][j]; dkr += part[2][q][j]; dki += part[3][q][j]; }
            d_theta[r * ld + h * hd + j] = -dqr * qi_s[j] + dqi * qr_s[j];
            d_theta[r * ld + w + h * hd + j] = -dkr * ki_s[j] + dki * kr_s[j];
        }
    }
#undef BAYES_AT
    // dλ summed over j inside the block, one atomic per feature and block.
    __syncthreads();
    for (i64 m = 0; m < hd; m++) {
        float a0 = bayes_warp_sum(dlr[m], mask, lanes), a1 = bayes_warp_sum(dli[m], mask, lanes);
        if (lead) { part[0][warp][m] = a0; part[1][warp][m] = a1; }
    }
    __syncthreads();
    float glr = 0.0f, gli = 0.0f;
    for (int q = 0; q < warps; q++) { glr += part[0][q][j]; gli += part[1][q][j]; }
    i64 col = h * hd + j;
    float rd = sigmoid_f(params[decay_off + col]), b = params[decay_off + w + col];
    float er = cosf(b), ei = sinf(b);
    atomicAdd(grads + decay_off + col, rd * (1.0f - rd) * (glr * er + gli * ei));
    atomicAdd(grads + decay_off + w + col, rd * (-glr * ei + gli * er));
}

// ── Factorized output: logits of the members of each row's group ──

extern "C" __global__ void group_member_logits(const float* x, i64 row_off, i64 rows, i64 w, const float* params, i64 er, i64 ei, i64 bias, const unsigned int* groups, i64 group, i64 vocab, float* logits) {
    GRID_STRIDE(idx, rows * group) {
        i64 r = idx / group, b = idx % group, xr = row_off + r;
        unsigned int a = groups[xr];
        if (a == 0xffffffffu) { logits[idx] = 0.0f; continue; }
        i64 v = (i64)a * group + b;
        if (v >= vocab) { logits[idx] = -1e30f; continue; }
        float acc = 0.0f;
        for (i64 k = 0; k < w; k++) acc += x[xr * 2 * w + k] * params[er + v * w + k] + x[xr * 2 * w + w + k] * params[ei + v * w + k];
        logits[idx] = acc + params[bias + v];
    }
}

// dx: one thread per (row, column of the planar row).
extern "C" __global__ void group_member_dx(const float* d_logits, i64 row_off, i64 rows, i64 w, const float* params, i64 er, i64 ei, const unsigned int* groups, i64 group, i64 vocab, float* dx) {
    GRID_STRIDE(idx, rows * 2 * w) {
        i64 r = idx / (2 * w), k = idx % (2 * w), xr = row_off + r;
        unsigned int a = groups[xr];
        if (a == 0xffffffffu) continue;
        i64 table = k < w ? er : ei, kk = k < w ? k : k - w;
        float acc = 0.0f;
        for (i64 b = 0; b < group; b++) {
            i64 v = (i64)a * group + b;
            if (v >= vocab) break;
            acc += d_logits[r * group + b] * params[table + v * w + kk];
        }
        dx[xr * 2 * w + k] += acc;
    }
}

// Embedding and bias gradients: one thread per (row, member), atomic adds.
extern "C" __global__ void group_member_grads(const float* d_logits, const float* x, i64 row_off, i64 rows, i64 w, i64 er, i64 ei, i64 bias, const unsigned int* groups, i64 group, i64 vocab, float* grads) {
    GRID_STRIDE(idx, rows * group) {
        i64 r = idx / group, b = idx % group, xr = row_off + r;
        unsigned int a = groups[xr];
        if (a == 0xffffffffu) continue;
        i64 v = (i64)a * group + b;
        float g = d_logits[idx];
        if (v >= vocab || g == 0.0f) continue;
        for (i64 k = 0; k < w; k++) {
            atomicAdd(grads + er + v * w + k, g * x[xr * 2 * w + k]);
            atomicAdd(grads + ei + v * w + k, g * x[xr * 2 * w + w + k]);
        }
        atomicAdd(grads + bias + v, g);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Bayes recurrence with the delta rule (see Backend::bayes_delta_scan). The value columns j of the state are
// independent (u_j, e_j and the readout N_j only touch column j), so one block per (sequence, head) walks the
// sequence step by step with 16 lanes per column: lane l holds the rows m = l, l + 16, l + 32, l + 48 of column
// j = threadIdx / 16 in registers (blockDim = 16 hd, hd even and <= 64). Sums over m are 16-lane shuffles; no
// shared memory in the forward pass. Linear in the sequence length, any length.
// ---------------------------------------------------------------------------------------------------------------

#define DELTA_ROWS 4
#define DELTA_ST(bh, c, m, j) (((((bh) * chunks + (c)) * hd + (m)) * hd + (j)) * 2)
#define DELTA_SCR(bh, i, m, j) (((((bh) * chunk + (i)) * hd + (m)) * hd + (j)) * 2)

__device__ __forceinline__ float delta_sum16(float x) {
    for (int o = 8; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 16);
    return x;
}

__device__ __forceinline__ float delta_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

extern "C" __global__ void __launch_bounds__(1024) bayes_delta_fwd(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, float* out, float* states) {
    const i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, w = heads * hd, chunks = (seq_len + chunk - 1) / chunk;
    const int j = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const bool col = j < hd;
    const float norm = rsqrtf((float)hd);
    float lr[DELTA_ROWS], li[DELTA_ROWS], sr[DELTA_ROWS], si[DELTA_ROWS], kr[DELTA_ROWS], ki[DELTA_ROWS];
    for (int k = 0; k < DELTA_ROWS; k++) {
        const i64 m = lane + 16 * k;
        sr[k] = si[k] = 0.0f;
        lr[k] = li[k] = 0.0f;
        if (m < hd) {
            const i64 c = h * hd + m;
            const float rad = delta_sigmoid(params[decay_off + c]), ang = params[decay_off + w + c];
            lr[k] = rad * cosf(ang);
            li[k] = rad * sinf(ang);
        }
    }
    for (i64 t = 0; t < seq_len; t++) {
        const i64 r = s * seq_len + t;
        if (t % chunk == 0 && col) {
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd) {
                    const i64 o = DELTA_ST(bh, t / chunk, m, j);
                    states[o] = sr[k];
                    states[o + 1] = si[k];
                }
            }
        }
        const float beta = delta_sigmoid(theta[r * ld + 3 * w + h * hd]);
        float ur = 0.0f, ui = 0.0f;
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            kr[k] = ki[k] = 0.0f;
            if (m < hd) {
                float sn, cs;
                sincosf(theta[r * ld + w + h * hd + m], &sn, &cs);
                kr[k] = cs * norm;
                ki[k] = sn * norm;
                const float pr = lr[k] * sr[k] - li[k] * si[k], pi = lr[k] * si[k] + li[k] * sr[k];
                sr[k] = pr;
                si[k] = pi;
                ur += kr[k] * pr + ki[k] * pi;
                ui += kr[k] * pi - ki[k] * pr;
            }
        }
        ur = delta_sum16(ur);
        ui = delta_sum16(ui);
        const float er = col ? v[r * ld + h * hd + j] - ur : 0.0f, ei = col ? v[r * ld + 2 * w + h * hd + j] - ui : 0.0f;
        float nr = 0.0f, ni = 0.0f;
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            if (m < hd) {
                sr[k] += beta * (kr[k] * er - ki[k] * ei);
                si[k] += beta * (kr[k] * ei + ki[k] * er);
                float qs, qc;
                sincosf(theta[r * ld + h * hd + m], &qs, &qc);
                nr += qc * sr[k] + qs * si[k];
                ni += qc * si[k] - qs * sr[k];
            }
        }
        nr = delta_sum16(nr);
        ni = delta_sum16(ni);
        if (col && lane == 0) {
            out[r * ld + h * hd + j] = nr;
            out[r * ld + 2 * w + h * hd + j] = ni;
        }
    }
}

// Backward: chunks from last to first; each chunk recomputes its states from the checkpoint into `scratch`
// (chunk x hd x hd complex per block), then walks its steps backwards with the adjoint R of the state:
// R = fut + φq dN^T, w = κ^H R, dv = β w, dβ = Re Σ_j conj(w_j) e_j, dκ = β (R conj(e) − S' conj(w)),
// G = R − β κ w^T, dλ += G conj(S_{t-1}), fut = conj(λ) G. Sums over the columns j (dθq, dθk, dβ) go through
// shared memory, the decay gradients are added with atomicAdd (one per block and feature).
extern "C" __global__ void __launch_bounds__(1024) bayes_delta_bwd(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* d_out, const float* states, float* scratch, float* d_theta, float* d_v, float* grads) {
    __shared__ float red_q[64 * 64], red_k[64 * 64], red_b[64];
    const i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, w = heads * hd, chunks = (seq_len + chunk - 1) / chunk;
    const int j = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const bool col = j < hd;
    const float norm = rsqrtf((float)hd);
    float lr[DELTA_ROWS], li[DELTA_ROWS], fr[DELTA_ROWS], fi[DELTA_ROWS], gl_r[DELTA_ROWS], gl_i[DELTA_ROWS];
    float cr[DELTA_ROWS], ci[DELTA_ROWS];
    for (int k = 0; k < DELTA_ROWS; k++) {
        const i64 m = lane + 16 * k;
        lr[k] = li[k] = fr[k] = fi[k] = gl_r[k] = gl_i[k] = 0.0f;
        if (m < hd) {
            const i64 c = h * hd + m;
            const float rad = delta_sigmoid(params[decay_off + c]), ang = params[decay_off + w + c];
            lr[k] = rad * cosf(ang);
            li[k] = rad * sinf(ang);
        }
    }
    for (i64 c = chunks - 1; c >= 0; c--) {
        const i64 t0 = c * chunk, n = min(chunk, seq_len - t0);
        // Recompute the states of the chunk: S after step i at scratch index i; the checkpoint S_{t0-1} in c*.
        float sr[DELTA_ROWS], si[DELTA_ROWS];
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            cr[k] = ci[k] = 0.0f;
            if (m < hd && col) {
                const i64 o = DELTA_ST(bh, c, m, j);
                cr[k] = states[o];
                ci[k] = states[o + 1];
            }
            sr[k] = cr[k];
            si[k] = ci[k];
        }
        for (i64 i = 0; i < n; i++) {
            const i64 r = s * seq_len + t0 + i;
            const float beta = delta_sigmoid(theta[r * ld + 3 * w + h * hd]);
            float ur = 0.0f, ui = 0.0f, kr[DELTA_ROWS], ki[DELTA_ROWS];
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                kr[k] = ki[k] = 0.0f;
                if (m < hd) {
                    float sn, cs;
                    sincosf(theta[r * ld + w + h * hd + m], &sn, &cs);
                    kr[k] = cs * norm;
                    ki[k] = sn * norm;
                    const float pr = lr[k] * sr[k] - li[k] * si[k], pi = lr[k] * si[k] + li[k] * sr[k];
                    sr[k] = pr;
                    si[k] = pi;
                    ur += kr[k] * pr + ki[k] * pi;
                    ui += kr[k] * pi - ki[k] * pr;
                }
            }
            ur = delta_sum16(ur);
            ui = delta_sum16(ui);
            const float er = col ? v[r * ld + h * hd + j] - ur : 0.0f, ei = col ? v[r * ld + 2 * w + h * hd + j] - ui : 0.0f;
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd) {
                    sr[k] += beta * (kr[k] * er - ki[k] * ei);
                    si[k] += beta * (kr[k] * ei + ki[k] * er);
                    if (col) {
                        const i64 o = DELTA_SCR(bh, i, m, j);
                        scratch[o] = sr[k];
                        scratch[o + 1] = si[k];
                    }
                }
            }
        }
        for (i64 i = n - 1; i >= 0; i--) {
            const i64 r = s * seq_len + t0 + i;
            const float beta = delta_sigmoid(theta[r * ld + 3 * w + h * hd]);
            const float dnr = col ? d_out[r * ld + h * hd + j] : 0.0f, dni = col ? d_out[r * ld + 2 * w + h * hd + j] : 0.0f;
            float rr[DELTA_ROWS], ri[DELTA_ROWS], pr[DELTA_ROWS], pi[DELTA_ROWS], kr[DELTA_ROWS], ki[DELTA_ROWS], kc[DELTA_ROWS], ks[DELTA_ROWS];
            float ur = 0.0f, ui = 0.0f, wr = 0.0f, wi = 0.0f;
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                rr[k] = ri[k] = pr[k] = pi[k] = kr[k] = ki[k] = kc[k] = ks[k] = 0.0f;
                if (m < hd && col) {
                    float qs, qc;
                    sincosf(theta[r * ld + h * hd + m], &qs, &qc);
                    sincosf(theta[r * ld + w + h * hd + m], &ks[k], &kc[k]);
                    kr[k] = kc[k] * norm;
                    ki[k] = ks[k] * norm;
                    // R = fut + φq dN;  dφq = S_t conj(dN) -> dθq contribution of column j
                    rr[k] = fr[k] + qc * dnr - qs * dni;
                    ri[k] = fi[k] + qc * dni + qs * dnr;
                    const i64 o = DELTA_SCR(bh, i, m, j);
                    const float tr = scratch[o], ti = scratch[o + 1];
                    const float gr = tr * dnr + ti * dni, gi = ti * dnr - tr * dni;
                    red_q[j * hd + m] = -gr * qs + gi * qc;
                    // S' = λ S_{t-1}
                    float qr_, qi_;
                    if (i > 0) {
                        const i64 op = DELTA_SCR(bh, i - 1, m, j);
                        qr_ = scratch[op];
                        qi_ = scratch[op + 1];
                    } else {
                        qr_ = cr[k];
                        qi_ = ci[k];
                    }
                    pr[k] = qr_;
                    pi[k] = qi_;
                    const float sp_r = lr[k] * qr_ - li[k] * qi_, sp_i = lr[k] * qi_ + li[k] * qr_;
                    ur += kr[k] * sp_r + ki[k] * sp_i;
                    ui += kr[k] * sp_i - ki[k] * sp_r;
                    wr += kr[k] * rr[k] + ki[k] * ri[k];
                    wi += kr[k] * ri[k] - ki[k] * rr[k];
                }
            }
            ur = delta_sum16(ur);
            ui = delta_sum16(ui);
            wr = delta_sum16(wr);
            wi = delta_sum16(wi);
            const float er = col ? v[r * ld + h * hd + j] - ur : 0.0f, ei = col ? v[r * ld + 2 * w + h * hd + j] - ui : 0.0f;
            if (col && lane == 0) {
                d_v[r * ld + h * hd + j] = beta * wr;
                d_v[r * ld + 2 * w + h * hd + j] = beta * wi;
                red_b[j] = wr * er + wi * ei;
            }
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd && col) {
                    const float sp_r = lr[k] * pr[k] - li[k] * pi[k], sp_i = lr[k] * pi[k] + li[k] * pr[k];
                    const float gr = beta * (rr[k] * er + ri[k] * ei - (sp_r * wr + sp_i * wi));
                    const float gi = beta * (ri[k] * er - rr[k] * ei - (sp_i * wr - sp_r * wi));
                    red_k[j * hd + m] = norm * (-gr * ks[k] + gi * kc[k]);
                    const float g_r = rr[k] - beta * (kr[k] * wr - ki[k] * wi), g_i = ri[k] - beta * (kr[k] * wi + ki[k] * wr);
                    gl_r[k] += g_r * pr[k] + g_i * pi[k];
                    gl_i[k] += g_i * pr[k] - g_r * pi[k];
                    fr[k] = lr[k] * g_r + li[k] * g_i;
                    fi[k] = lr[k] * g_i - li[k] * g_r;
                }
            }
            __syncthreads();
            const int tid = threadIdx.x;
            if (tid < hd) {
                float a = 0.0f;
                for (i64 jj = 0; jj < hd; jj++) a += red_q[jj * hd + tid];
                d_theta[r * ld + h * hd + tid] = a;
            } else if (tid < 2 * hd) {
                float a = 0.0f;
                for (i64 jj = 0; jj < hd; jj++) a += red_k[jj * hd + tid - hd];
                d_theta[r * ld + w + h * hd + tid - hd] = a;
            } else if (tid == 2 * hd) {
                float a = 0.0f;
                for (i64 jj = 0; jj < hd; jj++) a += red_b[jj];
                d_theta[r * ld + 3 * w + h * hd] = a * beta * (1.0f - beta);
            }
            __syncthreads();
        }
    }
    // Decay gradients: Σ over the columns, then λ = sigmoid(a) e^{ib} -> da, db.
    for (int k = 0; k < DELTA_ROWS; k++) {
        const i64 m = lane + 16 * k;
        if (m < hd && col) {
            red_q[j * hd + m] = gl_r[k];
            red_k[j * hd + m] = gl_i[k];
        }
    }
    __syncthreads();
    if ((i64)threadIdx.x < hd) {
        const i64 m = threadIdx.x, c = h * hd + m;
        float gr = 0.0f, gi = 0.0f;
        for (i64 jj = 0; jj < hd; jj++) {
            gr += red_q[jj * hd + m];
            gi += red_k[jj * hd + m];
        }
        const float rad = delta_sigmoid(params[decay_off + c]), ang = params[decay_off + w + c];
        const float er = cosf(ang), ei = sinf(ang);
        atomicAdd(grads + decay_off + c, rad * (1.0f - rad) * (gr * er + gi * ei));
        atomicAdd(grads + decay_off + w + c, rad * (gr * -ei + gi * er));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pyramid attention (see Backend::pyramid_attention). Levels >= 1 of the Haar pyramid are stored per sequence at
// row s T + off(l) + b, off(l) = Σ_{i=1}^{l-1} floor(T / 2^i), head-planar (per head [re(hd) | im(hd)], 2w floats).
//
// Tiled kernels: one block per (sequence, tile of PT_Q consecutive queries, head), PT_THREADS threads. The candidates
// of neighbouring queries are almost the same, so the block takes the union of their candidates per level (a range of
// blocks of that level), walks it in chunks of PT_C candidates loaded once into shared memory for all PT_Q queries,
// and masks the pairs (query, candidate) that are not candidates of that query (see pyramid_levels in backend.rs).
// Forward: online softmax (running maximum and sum per query). Backward: dq in registers, dk / dv summed over the
// tile's queries in shared memory and added to global memory once per tile and chunk.
// ---------------------------------------------------------------------------------------------------------------

#define PT_Q 16
#define PT_C 16
#define PT_THREADS 256
#define PT_MAXL 24
#define PT_D 128
#define PT_DS 129
#define PT_PER_THREAD ((PT_Q * PT_D) / PT_THREADS)

__device__ __forceinline__ i64 pyr_offset(i64 seq_len, int level) {
    i64 o = 0;
    for (int i = 1; i < level; i++) o += seq_len >> i;
    return o;
}

__device__ __forceinline__ float pyr_value(const float* qkv, const float* pv, int level, i64 row, i64 w, i64 h, i64 hd, i64 d) {
    if (level == 0) return qkv[row * 6 * w + (d < hd ? 2 * w + h * hd + d : 5 * w + h * hd + d - hd)];
    return pv[row * 2 * w + h * 2 * hd + d];
}

// Shared state of a tile: candidate ranges [qa, qe) per query and level (level 0 in positions, levels >= 1 in
// blocks of that level), their union per level (first block ua, count cnt, index of its first candidate pre) and
// the buffer offsets of the levels.
struct PyrTile {
    int qa[PT_Q][PT_MAXL];
    int qe[PT_Q][PT_MAXL];
    int ua[PT_MAXL];
    int cnt[PT_MAXL];
    int pre[PT_MAXL];
    i64 off[PT_MAXL];
    int total;
    int cl[PT_C];
    int cb[PT_C];
};

__device__ void pyr_tile_setup(PyrTile& tl, i64 seq_len, i64 t0, i64 window, i64 blocks) {
    const int tid = threadIdx.x;
    if (tid < PT_Q) {
        for (int l = 0; l < PT_MAXL; l++) tl.qa[tid][l] = tl.qe[tid][l] = 0;
        const i64 t = t0 + tid;
        if (t < seq_len) {
            const i64 end = t + 1;
            i64 lo = end > window ? (end - window) / 2 * 2 : 0;
            tl.qa[tid][0] = (int)lo;
            tl.qe[tid][0] = (int)end;
            for (int level = 1; lo > 0 && level < PT_MAXL; level++) {
                const i64 size = (i64)1 << level, want = blocks * size;
                const i64 next = lo > want ? (lo - want) / (2 * size) * (2 * size) : 0;
                tl.qa[tid][level] = (int)(next / size);
                tl.qe[tid][level] = (int)(lo / size);
                lo = next;
            }
        }
    } else if (tid < PT_Q + PT_MAXL) {
        tl.off[tid - PT_Q] = pyr_offset(seq_len, tid - PT_Q);
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int l = 0; l < PT_MAXL; l++) {
            int a = 0x7fffffff, e = 0;
            for (int q = 0; q < PT_Q; q++) {
                if (tl.qa[q][l] < tl.qe[q][l]) {
                    a = min(a, tl.qa[q][l]);
                    e = max(e, tl.qe[q][l]);
                }
            }
            tl.ua[l] = e > 0 ? a : 0;
            tl.cnt[l] = e > 0 ? e - a : 0;
            tl.pre[l] = n;
            n += tl.cnt[l];
        }
        tl.total = n;
    }
    __syncthreads();
}

// Level and block of the candidates c0 .. c0 + PT_C - 1 of the union (level -1 past the end); then a barrier.
__device__ void pyr_tile_chunk(PyrTile& tl, int c0) {
    const int tid = threadIdx.x;
    if (tid < PT_C) {
        const int idx = c0 + tid;
        int lvl = -1, b = 0;
        if (idx < tl.total) {
            for (int l = 0; l < PT_MAXL; l++) {
                if (idx >= tl.pre[l] && idx < tl.pre[l] + tl.cnt[l]) {
                    lvl = l;
                    b = tl.ua[l] + idx - tl.pre[l];
                    break;
                }
            }
        }
        tl.cl[tid] = lvl;
        tl.cb[tid] = b;
    }
    __syncthreads();
}

__device__ __forceinline__ bool pyr_tile_valid(const PyrTile& tl, int q, int c) {
    const int l = tl.cl[c];
    return l >= 0 && tl.qa[q][l] <= tl.cb[c] && tl.cb[c] < tl.qe[q][l];
}

// Buffer row of candidate c of the current chunk (level 0: the token row; else the pyramid row).
__device__ __forceinline__ i64 pyr_tile_row(const PyrTile& tl, i64 s, i64 seq_len, int c) {
    const int l = tl.cl[c];
    return s * seq_len + (l == 0 ? 0 : tl.off[l]) + tl.cb[c];
}

// Keys and values of the current chunk into ks / vs (zero past the end of the union); then a barrier.
__device__ void pyr_tile_load(const PyrTile& tl, const float* kh, const float* qkv, const float* pk, const float* pv, i64 s, i64 seq_len, i64 w, i64 h, i64 hd, float (*ks)[PT_DS], float (*vs)[PT_DS]) {
    const int d2 = (int)(2 * hd);
    for (int i = threadIdx.x; i < PT_C * d2; i += PT_THREADS) {
        const int c = i / d2, d = i % d2, l = tl.cl[c];
        float k = 0.0f, v = 0.0f;
        if (l >= 0) {
            const i64 row = pyr_tile_row(tl, s, seq_len, c);
            k = (l == 0 ? kh : pk)[row * 2 * w + h * d2 + d];
            v = pyr_value(qkv, pv, l, row, w, h, hd, d);
        }
        ks[c][d] = k;
        vs[c][d] = v;
    }
    __syncthreads();
}

// One part of the current chunk into buf (zero past the end of the union and, for the details, on level 0):
// 0 keys, 1 values, 2 detail keys, 3 detail values (D = (first child - second child) / 2); then a barrier.
__device__ void pyr_tile_load_part(const PyrTile& tl, const float* kh, const float* qkv, const float* pk, const float* pv, i64 s, i64 seq_len, i64 w, i64 h, i64 hd, float (*buf)[PT_DS], int part) {
    const int d2 = (int)(2 * hd);
    for (int i = threadIdx.x; i < PT_C * d2; i += PT_THREADS) {
        const int c = i / d2, d = i % d2, l = tl.cl[c];
        float x = 0.0f;
        if (part < 2 && l >= 0) {
            const i64 row = pyr_tile_row(tl, s, seq_len, c);
            x = part == 0 ? (l == 0 ? kh : pk)[row * 2 * w + h * d2 + d] : pyr_value(qkv, pv, l, row, w, h, hd, d);
        } else if (part >= 2 && l > 0) {
            const i64 r1 = s * seq_len + (l == 1 ? 0 : tl.off[l - 1]) + 2 * (i64)tl.cb[c];
            if (part == 2) {
                const float* src = l == 1 ? kh : pk;
                x = 0.5f * (src[r1 * 2 * w + h * d2 + d] - src[(r1 + 1) * 2 * w + h * d2 + d]);
            } else {
                x = 0.5f * (pyr_value(qkv, pv, l - 1, r1, w, h, hd, d) - pyr_value(qkv, pv, l - 1, r1 + 1, w, h, hd, d));
            }
        }
        buf[c][d] = x;
    }
    __syncthreads();
}

// Sum (op 0) or maximum (op 1) over the 16 lanes of a half warp.
__device__ __forceinline__ float pyr_half_reduce(float x, int op) {
    for (int o = 8; o > 0; o >>= 1) {
        const float y = __shfl_xor_sync(0xffffffff, x, o);
        x = op ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Detail correction (EngineConfig::pyramid_detail_correction): strengths alpha per level (first PT_CORRL levels,
// higher levels share the last) and head at params[corr + (min(l, PT_CORRL) - 1) heads + h]; corr < 0: off. The
// Haar detail D = (first half - second half) / 2 of candidate c comes from its two children (level l - 1); the
// kernels stage it chunk by chunk in the key / value buffers (pyr_tile_load_part), so the shared memory stays the same.
#define PT_CORRL 16

__device__ __forceinline__ float pyr_ln_cosh(float u) {
    const float a = fabsf(u);
    return a + log1pf(__expf(-2.0f * a)) - 0.69314718f;
}

// Row of the first child (level l - 1) of candidate c of the current chunk (level l >= 1).
__device__ __forceinline__ i64 pyr_child_row(const PyrTile& tl, i64 s, i64 seq_len, int c) {
    const int l = tl.cl[c];
    return s * seq_len + (l == 1 ? 0 : tl.off[l - 1]) + 2 * (i64)tl.cb[c];
}

// Adds g (key, value: false) or g (value) to child entry (level l - 1, first child row r1 + k) of head h.
__device__ __forceinline__ void pyr_child_add(float* d_kh, float* d_qkv, float* d_pk, float* d_pv, int l, i64 row, bool value, i64 w, i64 h, i64 hd, int d, float g) {
    if (g == 0.0f) return;
    if (l == 1) {
        if (value) atomicAdd(d_qkv + row * 6 * w + (d < hd ? 2 * w + h * hd + d : 5 * w + h * hd + d - hd), g);
        else atomicAdd(d_kh + row * 2 * w + h * 2 * hd + d, g);
    } else {
        atomicAdd((value ? d_pv : d_pk) + row * 2 * w + h * 2 * hd + d, g);
    }
}

extern "C" __global__ void pyramid_build_level(const float* kh, const float* qkv, float* pk, float* pv, i64 seqs, i64 seq_len, i64 heads, i64 hd, i64 level) {
    const i64 w = heads * hd, n = seq_len >> level, total = seqs * n * 2 * w;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
        const i64 x = i % (2 * w), b = (i / (2 * w)) % n, s = i / (2 * w * n);
        const i64 row = s * seq_len + pyr_offset(seq_len, (int)level) + b;
        float k0, k1, v0, v1;
        if (level == 1) {
            const i64 r0 = s * seq_len + 2 * b, r1 = r0 + 1, h = x / (2 * hd), d = x % (2 * hd);
            k0 = kh[r0 * 2 * w + x];
            k1 = kh[r1 * 2 * w + x];
            v0 = pyr_value(qkv, pv, 0, r0, w, h, hd, d);
            v1 = pyr_value(qkv, pv, 0, r1, w, h, hd, d);
        } else {
            const i64 r0 = s * seq_len + pyr_offset(seq_len, (int)level - 1) + 2 * b, r1 = r0 + 1;
            k0 = pk[r0 * 2 * w + x];
            k1 = pk[r1 * 2 * w + x];
            v0 = pv[r0 * 2 * w + x];
            v1 = pv[r1 * 2 * w + x];
        }
        pk[row * 2 * w + x] = 0.5f * (k0 + k1);
        pv[row * 2 * w + x] = 0.5f * (v0 + v1);
    }
}

extern "C" __global__ void pyramid_build_level_backward(float* d_pk, float* d_pv, float* d_kh, float* d_qkv, i64 seqs, i64 seq_len, i64 heads, i64 hd, i64 level) {
    const i64 w = heads * hd, n = seq_len >> level, total = seqs * n * 2 * w;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < total; i += (i64)gridDim.x * blockDim.x) {
        const i64 x = i % (2 * w), b = (i / (2 * w)) % n, s = i / (2 * w * n);
        const i64 row = s * seq_len + pyr_offset(seq_len, (int)level) + b;
        const float gk = 0.5f * d_pk[row * 2 * w + x], gv = 0.5f * d_pv[row * 2 * w + x];
        for (i64 c = 2 * b; c < 2 * b + 2; c++) {
            if (level == 1) {
                const i64 r0 = s * seq_len + c, h = x / (2 * hd), d = x % (2 * hd);
                d_kh[r0 * 2 * w + x] += gk;
                d_qkv[r0 * 6 * w + (d < hd ? 2 * w + h * hd + d : 5 * w + h * hd + d - hd)] += gv;
            } else {
                const i64 r0 = s * seq_len + pyr_offset(seq_len, (int)level - 1) + c;
                d_pk[r0 * 2 * w + x] += gk;
                d_pv[r0 * 2 * w + x] += gv;
            }
        }
    }
}

// Tiled forward pass: grid (sequences x tiles x heads), PT_THREADS threads; thread = (query q = tid / 16, candidate
// c = tid % 16) for the scores, (query, channel) pairs for the output.
extern "C" __global__ void __launch_bounds__(PT_THREADS) pyramid_tile_fwd(const float* qh, const float* kh, const float* qkv, const float* pk, const float* pv, i64 seq_len, i64 heads, i64 hd, i64 window, i64 blocks, const float* params, i64 bias_off, i64 corr, float scale, float* att, float* lse) {
    __shared__ PyrTile tl;
    __shared__ float qs[PT_Q][PT_DS];
    __shared__ float ks[PT_C][PT_DS];
    __shared__ float vs[PT_C][PT_DS];
    __shared__ float ps[PT_Q][PT_C + 1];
    __shared__ float cv[PT_Q][PT_C + 1];
    __shared__ float ms[PT_Q], ls[PT_Q], al[PT_Q];
    const i64 tiles = (seq_len + PT_Q - 1) / PT_Q, h = blockIdx.x % heads, st = blockIdx.x / heads;
    const i64 s = st / tiles, t0 = (st % tiles) * PT_Q, w = heads * hd;
    const int tid = threadIdx.x, d2 = (int)(2 * hd), q = tid / PT_C, c = tid % PT_C;
    pyr_tile_setup(tl, seq_len, t0, window, blocks);
    for (int i = tid; i < PT_Q * d2; i += PT_THREADS) {
        const int qq = i / d2, d = i % d2;
        qs[qq][d] = t0 + qq < seq_len ? qh[(s * seq_len + t0 + qq) * 2 * w + h * d2 + d] : 0.0f;
    }
    if (tid < PT_Q) {
        ms[tid] = -3.0e38f;
        ls[tid] = 0.0f;
    }
    const float a = params[bias_off + h], cbias = params[bias_off + heads + h];
    float o[PT_PER_THREAD];
    for (int i = 0; i < PT_PER_THREAD; i++) o[i] = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 < tl.total; c0 += PT_C) {
        pyr_tile_chunk(tl, c0);
        // With the correction the two buffers hold keys and detail keys for the scores, then values and detail values.
        if (corr < 0) {
            pyr_tile_load(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, vs);
        } else {
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, 0);
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, vs, 2);
        }
        const bool ok = pyr_tile_valid(tl, q, c);
        float sc = __int_as_float(0xff800000), coef = 0.0f;
        if (ok) {
            float dot = 0.0f;
            for (int d = 0; d < d2; d++) dot += qs[q][d] * ks[c][d];
            const int l = tl.cl[c];
            sc = scale * dot + (0.69314718f + a) * l + (l > 0 ? cbias : 0.0f);
            if (corr >= 0 && l > 0) {
                // + alpha ln cosh(u) in the score, + alpha tanh(u) D_v in the value, u = scale q . D_k (D_k in vs).
                float du = 0.0f;
                for (int d = 0; d < d2; d++) du += qs[q][d] * vs[c][d];
                const float u = scale * du, ac = params[corr + (min(l, PT_CORRL) - 1) * heads + h];
                sc += ac * pyr_ln_cosh(u);
                coef = ac * tanhf(u);
            }
        }
        cv[q][c] = coef;
        const float mold = ms[q], mnew = fmaxf(mold, pyr_half_reduce(sc, 1));
        const float p = ok ? __expf(sc - mnew) : 0.0f;
        const float sum = pyr_half_reduce(p, 0), alpha = __expf(mold - mnew);
        ps[q][c] = p;
        __syncthreads();
        if (c == 0) {
            ms[q] = mnew;
            ls[q] = ls[q] * alpha + sum;
            al[q] = alpha;
        }
        __syncthreads();
        if (corr >= 0) {
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, 1);
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, vs, 3);
        }
        for (int i = 0; i < PT_PER_THREAD; i++) {
            const int idx = tid + i * PT_THREADS;
            if (idx < PT_Q * d2) {
                const int qq = idx / d2, d = idx % d2;
                float acc = o[i] * al[qq];
                if (corr < 0) {
                    for (int cc = 0; cc < PT_C; cc++) acc += ps[qq][cc] * vs[cc][d];
                } else {
                    for (int cc = 0; cc < PT_C; cc++) acc += ps[qq][cc] * (ks[cc][d] + cv[qq][cc] * vs[cc][d]);
                }
                o[i] = acc;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < PT_PER_THREAD; i++) {
        const int idx = tid + i * PT_THREADS;
        if (idx < PT_Q * d2) {
            const int qq = idx / d2, d = idx % d2;
            if (t0 + qq < seq_len) att[(s * seq_len + t0 + qq) * 2 * w + (d < hd ? h * hd + d : w + h * hd + d - hd)] = o[i] / ls[qq];
        }
    }
    if (tid < PT_Q && t0 + tid < seq_len) lse[(s * seq_len + t0 + tid) * heads + h] = ms[tid] + logf(ls[tid]);
}

// Tiled backward pass: p = exp(score - lse), ds = p (dp - d_att . att); dq = scale Σ ds k (registers), dk = scale
// Σ_q ds q and dv = Σ_q p d_att over the tile's queries, added to global memory once per tile and candidate.
extern "C" __global__ void __launch_bounds__(PT_THREADS) pyramid_tile_bwd(const float* qh, const float* kh, const float* qkv, const float* pk, const float* pv, const float* att, const float* lse, const float* d_att, i64 seq_len, i64 heads, i64 hd, i64 window, i64 blocks, const float* params, i64 bias_off, i64 corr, float scale, float* d_qh, float* d_kh, float* d_qkv, float* d_pk, float* d_pv, float* grads) {
    __shared__ PyrTile tl;
    __shared__ float qs[PT_Q][PT_DS];
    __shared__ float dos[PT_Q][PT_DS];
    __shared__ float ks[PT_C][PT_DS];
    __shared__ float vs[PT_C][PT_DS];
    __shared__ float ps[PT_Q][PT_C + 1];
    __shared__ float dss[PT_Q][PT_C + 1];
    __shared__ float dus[PT_Q][PT_C + 1];
    __shared__ float pts[PT_Q][PT_C + 1];
    __shared__ float gal[PT_CORRL];
    __shared__ float dd[PT_Q], ll[PT_Q];
    __shared__ float red[2][PT_THREADS / 32];
    const i64 tiles = (seq_len + PT_Q - 1) / PT_Q, h = blockIdx.x % heads, st = blockIdx.x / heads;
    const i64 s = st / tiles, t0 = (st % tiles) * PT_Q, w = heads * hd;
    const int tid = threadIdx.x, d2 = (int)(2 * hd), q = tid / PT_C, c = tid % PT_C;
    pyr_tile_setup(tl, seq_len, t0, window, blocks);
    for (int i = tid; i < PT_Q * d2; i += PT_THREADS) {
        const int qq = i / d2, d = i % d2;
        const bool in = t0 + qq < seq_len;
        const i64 row = s * seq_len + t0 + qq;
        qs[qq][d] = in ? qh[row * 2 * w + h * d2 + d] : 0.0f;
        dos[qq][d] = in ? d_att[row * 2 * w + (d < hd ? h * hd + d : w + h * hd + d - hd)] : 0.0f;
    }
    if (tid < PT_CORRL) gal[tid] = 0.0f;
    {
        // d_att . att per query: lanes c of query q over the channels c, c + 16, ...
        const i64 row = s * seq_len + t0 + q;
        float x = 0.0f;
        if (t0 + q < seq_len) {
            for (int d = c; d < d2; d += PT_C) {
                const i64 col = row * 2 * w + (d < hd ? h * hd + d : w + h * hd + d - hd);
                x += d_att[col] * att[col];
            }
        }
        x = pyr_half_reduce(x, 0);
        if (c == 0) {
            dd[q] = x;
            ll[q] = t0 + q < seq_len ? lse[row * heads + h] : 0.0f;
        }
    }
    const float a = params[bias_off + h], cbias = params[bias_off + heads + h];
    float dq[PT_PER_THREAD];
    for (int i = 0; i < PT_PER_THREAD; i++) dq[i] = 0.0f;
    float ga = 0.0f, gc = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 < tl.total; c0 += PT_C) {
        pyr_tile_chunk(tl, c0);
        pyr_tile_load(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, vs);
        float p = 0.0f, ds = 0.0f, du = 0.0f, pt = 0.0f;
        const bool valid = pyr_tile_valid(tl, q, c);
        float dot = 0.0f, dp = 0.0f, uq = 0.0f, odv = 0.0f;
        if (valid) {
            for (int d = 0; d < d2; d++) {
                dot += qs[q][d] * ks[c][d];
                dp += dos[q][d] * vs[c][d];
            }
        }
        if (corr >= 0) {
            // The buffers now take the detail keys and values (D = (first child - second child) / 2).
            __syncthreads();
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, 2);
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, vs, 3);
            if (valid && tl.cl[c] > 0) {
                for (int d = 0; d < d2; d++) {
                    uq += qs[q][d] * ks[c][d];
                    odv += dos[q][d] * vs[c][d];
                }
            }
        }
        if (valid) {
            const int l = tl.cl[c];
            float sc = scale * dot + (0.69314718f + a) * l + (l > 0 ? cbias : 0.0f);
            const bool cor = corr >= 0 && l > 0;
            float u = 0.0f, ac = 0.0f, th = 0.0f;
            if (cor) {
                u = scale * uq;
                ac = params[corr + (min(l, PT_CORRL) - 1) * heads + h];
                th = tanhf(u);
                sc += ac * pyr_ln_cosh(u);
                dp += ac * th * odv;
            }
            p = __expf(sc - ll[q]);
            ds = p * (dp - dd[q]);
            ga += ds * l;
            gc += l > 0 ? ds : 0.0f;
            if (cor) {
                du = ac * (ds * th + p * (1.0f - th * th) * odv);
                pt = p * ac * th;
                atomicAdd(&gal[min(l, PT_CORRL) - 1], ds * pyr_ln_cosh(u) + p * th * odv);
            }
        }
        ps[q][c] = p;
        dss[q][c] = ds;
        dus[q][c] = du;
        pts[q][c] = pt;
        __syncthreads();
        for (int i = 0; i < PT_PER_THREAD; i++) {
            const int idx = tid + i * PT_THREADS;
            if (idx < PT_Q * d2) {
                const int qq = idx / d2, d = idx % d2;
                float acc = 0.0f;
                // Without the correction ks holds the keys; with it the detail keys (the keys follow below).
                for (int cc = 0; cc < PT_C; cc++) acc += (corr < 0 ? dss[qq][cc] : dus[qq][cc]) * ks[cc][d];
                dq[i] += acc;
            }
        }
        if (corr >= 0) {
            __syncthreads();
            pyr_tile_load_part(tl, kh, qkv, pk, pv, s, seq_len, w, h, hd, ks, 0);
            for (int i = 0; i < PT_PER_THREAD; i++) {
                const int idx = tid + i * PT_THREADS;
                if (idx < PT_Q * d2) {
                    const int qq = idx / d2, d = idx % d2;
                    float acc = 0.0f;
                    for (int cc = 0; cc < PT_C; cc++) acc += dss[qq][cc] * ks[cc][d];
                    dq[i] += acc;
                }
            }
        }
        for (int idx = tid; idx < PT_C * d2; idx += PT_THREADS) {
            const int cc = idx / d2, d = idx % d2, l = tl.cl[cc];
            if (l < 0) continue;
            float gk = 0.0f, gv = 0.0f;
            for (int qq = 0; qq < PT_Q; qq++) {
                gk += dss[qq][cc] * qs[qq][d];
                gv += ps[qq][cc] * dos[qq][d];
            }
            const i64 row = pyr_tile_row(tl, s, seq_len, cc);
            if (l == 0) {
                if (gk != 0.0f) atomicAdd(d_kh + row * 2 * w + h * d2 + d, scale * gk);
                if (gv != 0.0f) atomicAdd(d_qkv + row * 6 * w + (d < hd ? 2 * w + h * hd + d : 5 * w + h * hd + d - hd), gv);
            } else {
                if (gk != 0.0f) atomicAdd(d_pk + row * 2 * w + h * d2 + d, scale * gk);
                if (gv != 0.0f) atomicAdd(d_pv + row * 2 * w + h * d2 + d, gv);
            }
            if (corr >= 0 && l > 0) {
                // D = (first - second) / 2: +/- half of the detail gradients to the two children.
                float gdk = 0.0f, gdv = 0.0f;
                for (int qq = 0; qq < PT_Q; qq++) {
                    gdk += dus[qq][cc] * qs[qq][d];
                    gdv += pts[qq][cc] * dos[qq][d];
                }
                const i64 r1 = pyr_child_row(tl, s, seq_len, cc);
                pyr_child_add(d_kh, d_qkv, d_pk, d_pv, l, r1, false, w, h, hd, d, 0.5f * scale * gdk);
                pyr_child_add(d_kh, d_qkv, d_pk, d_pv, l, r1 + 1, false, w, h, hd, d, -0.5f * scale * gdk);
                pyr_child_add(d_kh, d_qkv, d_pk, d_pv, l, r1, true, w, h, hd, d, 0.5f * gdv);
                pyr_child_add(d_kh, d_qkv, d_pk, d_pv, l, r1 + 1, true, w, h, hd, d, -0.5f * gdv);
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < PT_PER_THREAD; i++) {
        const int idx = tid + i * PT_THREADS;
        if (idx < PT_Q * d2) {
            const int qq = idx / d2, d = idx % d2;
            if (t0 + qq < seq_len) d_qh[(s * seq_len + t0 + qq) * 2 * w + h * d2 + d] = scale * dq[i];
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ga += __shfl_xor_sync(0xffffffff, ga, o);
        gc += __shfl_xor_sync(0xffffffff, gc, o);
    }
    if ((tid & 31) == 0) {
        red[0][tid >> 5] = ga;
        red[1][tid >> 5] = gc;
    }
    __syncthreads();
    if (tid == 0) {
        float sa = 0.0f, sc = 0.0f;
        for (int i = 0; i < PT_THREADS / 32; i++) {
            sa += red[0][i];
            sc += red[1][i];
        }
        atomicAdd(grads + bias_off + h, sa);
        atomicAdd(grads + bias_off + heads + h, sc);
    }
    if (corr >= 0 && tid < PT_CORRL && gal[tid] != 0.0f) atomicAdd(grads + corr + tid * heads + h, gal[tid]);
}

// ---------------------------------------------------------------------------------------------------------------
// Generalized Bayes recurrence (see Backend::bayes_gen_scan): mode 1 selective (per-token decay), mode 2 Kalman
// (uncertainty P per feature, gain g = P'/D). Same layout as the delta kernels: one block per (sequence, head),
// 16 lanes per value column j, lane l holds the rows m = l + 16 k in registers.
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float gen_softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

extern "C" __global__ void __launch_bounds__(1024) bayes_gen_fwd(int mode, const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, float* out, float* states) {
    const i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, w = heads * hd, chunks = (seq_len + chunk - 1) / chunk;
    const int j = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const bool col = j < hd, sel = mode == 1, kal = mode == 2;
    const float norm = rsqrtf((float)hd), root = sqrtf((float)hd);
    float sr[DELTA_ROWS], si[DELTA_ROWS], pk[DELTA_ROWS], rho[DELTA_ROWS], qn[DELTA_ROWS];
    for (int k = 0; k < DELTA_ROWS; k++) {
        const i64 m = lane + 16 * k;
        sr[k] = si[k] = 0.0f;
        pk[k] = 1.0f;
        rho[k] = qn[k] = 0.0f;
        if (m < hd && kal) {
            const i64 c = h * hd + m;
            const float rad = delta_sigmoid(params[decay_off + c]);
            rho[k] = rad * rad;
            qn[k] = (1.0f - rho[k]) * __expf(params[decay_off + 2 * w + c]);
        }
    }
    for (i64 t = 0; t < seq_len; t++) {
        const i64 r = s * seq_len + t;
        if (t % chunk == 0 && col) {
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd) {
                    const i64 o = DELTA_ST(bh, t / chunk, m, j);
                    states[o] = sr[k];
                    states[o + 1] = si[k];
                }
            }
        }
        float ur = 0.0f, ui = 0.0f, psum = 0.0f, kr[DELTA_ROWS], ki[DELTA_ROWS], pp[DELTA_ROWS];
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            kr[k] = ki[k] = pp[k] = 0.0f;
            if (m < hd) {
                const i64 c = h * hd + m;
                float pre = params[decay_off + c], ang = params[decay_off + w + c];
                if (sel) {
                    pre += params[decay_off + 2 * w + c] * theta[r * ld + 2 * w + c];
                    ang += params[decay_off + 3 * w + c] * theta[r * ld + 3 * w + c];
                }
                const float rad = delta_sigmoid(pre);
                float as, ac;
                sincosf(ang, &as, &ac);
                const float lr = rad * ac, li = rad * as;
                float sn, cs;
                sincosf(theta[r * ld + w + h * hd + m], &sn, &cs);
                kr[k] = cs * norm;
                ki[k] = sn * norm;
                const float a_r = lr * sr[k] - li * si[k], a_i = lr * si[k] + li * sr[k];
                sr[k] = a_r;
                si[k] = a_i;
                if (kal) {
                    pp[k] = rho[k] * pk[k] + qn[k];
                    psum += pp[k];
                    ur += kr[k] * a_r + ki[k] * a_i;
                    ui += kr[k] * a_i - ki[k] * a_r;
                }
            }
        }
        float er, ei, dd = 1.0f;
        if (kal) {
            ur = delta_sum16(ur);
            ui = delta_sum16(ui);
            psum = delta_sum16(psum);
            dd = psum / (float)hd + gen_softplus(theta[r * ld + 3 * w + h * hd]);
            er = col ? v[r * ld + h * hd + j] - ur : 0.0f;
            ei = col ? v[r * ld + 2 * w + h * hd + j] - ui : 0.0f;
        } else {
            er = col ? v[r * ld + h * hd + j] : 0.0f;
            ei = col ? v[r * ld + 2 * w + h * hd + j] : 0.0f;
        }
        float nr = 0.0f, ni = 0.0f;
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            if (m < hd) {
                const float gam = kal ? pp[k] / dd : root;
                sr[k] += gam * (kr[k] * er - ki[k] * ei);
                si[k] += gam * (kr[k] * ei + ki[k] * er);
                if (kal) pk[k] = pp[k] - pp[k] * pp[k] / ((float)hd * dd);
                float qs, qc;
                sincosf(theta[r * ld + h * hd + m], &qs, &qc);
                nr += qc * sr[k] + qs * si[k];
                ni += qc * si[k] - qs * sr[k];
            }
        }
        nr = delta_sum16(nr);
        ni = delta_sum16(ni);
        if (col && lane == 0) {
            out[r * ld + h * hd + j] = nr;
            out[r * ld + 2 * w + h * hd + j] = ni;
        }
    }
}

// Backward. Kalman: first the whole trajectory of P' and D into the scratch behind the chunk states (column group
// 0). Then chunks from last to first as in bayes_delta_bwd, with γ = g (Kalman) or sqrt(hd) and δ = 1 / 0:
// R = fut + φq dN^T, w = Σ_m γ conj(κ) R, dv = w, dκ = γ R conj(e) − δ S' conj(w), dγ = Re(κ conj(R) e),
// G = R − δ κ w^T, dλ = G conj(S_{t-1}), fut = conj(λ) G. Sums over the columns j go through shared memory in
// phases; the threads m < hd then carry the per-feature chains (selective decay gradients, the adjoint of P).
extern "C" __global__ void __launch_bounds__(1024) bayes_gen_bwd(int mode, const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* d_out, const float* states, float* scratch, float* d_theta, float* d_v, float* grads) {
    __shared__ float red_q[64 * 64], red_k[64 * 64], red_b[64];
    const i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, w = heads * hd, chunks = (seq_len + chunk - 1) / chunk;
    const int j = threadIdx.x >> 4, lane = threadIdx.x & 15, tid = threadIdx.x;
    const bool col = j < hd, sel = mode == 1, kal = mode == 2;
    const float norm = rsqrtf((float)hd), root = sqrtf((float)hd), hdf = (float)hd;
    float* kp = scratch + (i64)gridDim.x * chunk * hd * hd * 2 + bh * seq_len * (hd + 1);  // P'[t][m], then D[t]
    float* kd = kp + seq_len * hd;
    // The whole first warp runs this (delta_sum16 shuffles over the full warp mask); lanes 16..31 compute the same
    // values as 0..15 and only j == 0 writes.
    if (kal && tid < 32) {
        float pk[DELTA_ROWS], rho[DELTA_ROWS], qn[DELTA_ROWS];
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            pk[k] = 1.0f;
            rho[k] = qn[k] = 0.0f;
            if (m < hd) {
                const i64 c = h * hd + m;
                const float rad = delta_sigmoid(params[decay_off + c]);
                rho[k] = rad * rad;
                qn[k] = (1.0f - rho[k]) * __expf(params[decay_off + 2 * w + c]);
            }
        }
        for (i64 t = 0; t < seq_len; t++) {
            const i64 r = s * seq_len + t;
            float pp[DELTA_ROWS], psum = 0.0f;
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                pp[k] = 0.0f;
                if (m < hd) {
                    pp[k] = rho[k] * pk[k] + qn[k];
                    psum += pp[k];
                }
            }
            psum = delta_sum16(psum);
            const float dd = psum / hdf + gen_softplus(theta[r * ld + 3 * w + h * hd]);
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd) {
                    if (j == 0) kp[t * hd + m] = pp[k];
                    pk[k] = pp[k] - pp[k] * pp[k] / (hdf * dd);
                }
            }
            if (tid == 0) kd[t] = dd;
        }
    }
    __syncthreads();
    // Per-thread (rows k) accumulators: dλ of the fixed decays; per-feature (tid < hd) accumulators.
    float fr[DELTA_ROWS], fi[DELTA_ROWS], gl_r[DELTA_ROWS], gl_i[DELTA_ROWS], cr[DELTA_ROWS], ci[DELTA_ROWS];
    for (int k = 0; k < DELTA_ROWS; k++) fr[k] = fi[k] = gl_r[k] = gl_i[k] = 0.0f;
    float acc_a = 0.0f, acc_b = 0.0f, acc_ga = 0.0f, acc_gb = 0.0f, acc_rho = 0.0f, acc_q = 0.0f, dp_carry = 0.0f;
    for (i64 c = chunks - 1; c >= 0; c--) {
        const i64 t0 = c * chunk, n = min(chunk, seq_len - t0);
        float sr[DELTA_ROWS], si[DELTA_ROWS];
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            cr[k] = ci[k] = 0.0f;
            if (m < hd && col) {
                const i64 o = DELTA_ST(bh, c, m, j);
                cr[k] = states[o];
                ci[k] = states[o + 1];
            }
            sr[k] = cr[k];
            si[k] = ci[k];
        }
        for (i64 i = 0; i < n; i++) {
            const i64 t = t0 + i, r = s * seq_len + t;
            float ur = 0.0f, ui = 0.0f, kr[DELTA_ROWS], ki[DELTA_ROWS];
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                kr[k] = ki[k] = 0.0f;
                if (m < hd) {
                    const i64 cc = h * hd + m;
                    float pre = params[decay_off + cc], ang = params[decay_off + w + cc];
                    if (sel) {
                        pre += params[decay_off + 2 * w + cc] * theta[r * ld + 2 * w + cc];
                        ang += params[decay_off + 3 * w + cc] * theta[r * ld + 3 * w + cc];
                    }
                    const float rad = delta_sigmoid(pre);
                    float as, ac;
                    sincosf(ang, &as, &ac);
                    const float lr = rad * ac, li = rad * as;
                    float sn, cs;
                    sincosf(theta[r * ld + w + h * hd + m], &sn, &cs);
                    kr[k] = cs * norm;
                    ki[k] = sn * norm;
                    const float a_r = lr * sr[k] - li * si[k], a_i = lr * si[k] + li * sr[k];
                    sr[k] = a_r;
                    si[k] = a_i;
                    ur += kr[k] * a_r + ki[k] * a_i;
                    ui += kr[k] * a_i - ki[k] * a_r;
                }
            }
            ur = delta_sum16(ur);
            ui = delta_sum16(ui);
            const float vr = col ? v[r * ld + h * hd + j] : 0.0f, vi = col ? v[r * ld + 2 * w + h * hd + j] : 0.0f;
            const float er = kal ? vr - ur : vr, ei = kal ? vi - ui : vi;
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd) {
                    const float gam = kal ? kp[t * hd + m] / kd[t] : root;
                    sr[k] += gam * (kr[k] * er - ki[k] * ei);
                    si[k] += gam * (kr[k] * ei + ki[k] * er);
                    if (col) {
                        const i64 o = DELTA_SCR(bh, i, m, j);
                        scratch[o] = sr[k];
                        scratch[o + 1] = si[k];
                    }
                }
            }
        }
        for (i64 i = n - 1; i >= 0; i--) {
            const i64 t = t0 + i, r = s * seq_len + t;
            const float dnr = col ? d_out[r * ld + h * hd + j] : 0.0f, dni = col ? d_out[r * ld + 2 * w + h * hd + j] : 0.0f;
            const float dd = kal ? kd[t] : 1.0f;
            float rr[DELTA_ROWS], ri[DELTA_ROWS], pr[DELTA_ROWS], pi[DELTA_ROWS], kr[DELTA_ROWS], ki[DELTA_ROWS], kc[DELTA_ROWS], ks[DELTA_ROWS];
            float lr[DELTA_ROWS], li[DELTA_ROWS], gam[DELTA_ROWS], dgk[DELTA_ROWS], dl_r[DELTA_ROWS], dl_i[DELTA_ROWS];
            float ur = 0.0f, ui = 0.0f, wr = 0.0f, wi = 0.0f;
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                rr[k] = ri[k] = pr[k] = pi[k] = kr[k] = ki[k] = kc[k] = ks[k] = lr[k] = li[k] = gam[k] = dgk[k] = dl_r[k] = dl_i[k] = 0.0f;
                if (m < hd && col) {
                    const i64 cc = h * hd + m;
                    float pre = params[decay_off + cc], ang = params[decay_off + w + cc];
                    if (sel) {
                        pre += params[decay_off + 2 * w + cc] * theta[r * ld + 2 * w + cc];
                        ang += params[decay_off + 3 * w + cc] * theta[r * ld + 3 * w + cc];
                    }
                    const float rad = delta_sigmoid(pre);
                    float as, ac;
                    sincosf(ang, &as, &ac);
                    lr[k] = rad * ac;
                    li[k] = rad * as;
                    gam[k] = kal ? kp[t * hd + m] / dd : root;
                    float qs, qc;
                    sincosf(theta[r * ld + h * hd + m], &qs, &qc);
                    sincosf(theta[r * ld + w + h * hd + m], &ks[k], &kc[k]);
                    kr[k] = kc[k] * norm;
                    ki[k] = ks[k] * norm;
                    rr[k] = fr[k] + qc * dnr - qs * dni;
                    ri[k] = fi[k] + qc * dni + qs * dnr;
                    const i64 o = DELTA_SCR(bh, i, m, j);
                    const float tr = scratch[o], ti = scratch[o + 1];
                    const float gr = tr * dnr + ti * dni, gi = ti * dnr - tr * dni;
                    red_q[j * hd + m] = -gr * qs + gi * qc;
                    float qr_, qi_;
                    if (i > 0) {
                        const i64 op = DELTA_SCR(bh, i - 1, m, j);
                        qr_ = scratch[op];
                        qi_ = scratch[op + 1];
                    } else {
                        qr_ = cr[k];
                        qi_ = ci[k];
                    }
                    pr[k] = qr_;
                    pi[k] = qi_;
                    const float sp_r = lr[k] * qr_ - li[k] * qi_, sp_i = lr[k] * qi_ + li[k] * qr_;
                    ur += kr[k] * sp_r + ki[k] * sp_i;
                    ui += kr[k] * sp_i - ki[k] * sp_r;
                    wr += gam[k] * (kr[k] * rr[k] + ki[k] * ri[k]);
                    wi += gam[k] * (kr[k] * ri[k] - ki[k] * rr[k]);
                }
            }
            ur = delta_sum16(ur);
            ui = delta_sum16(ui);
            wr = delta_sum16(wr);
            wi = delta_sum16(wi);
            const float vr = col ? v[r * ld + h * hd + j] : 0.0f, vi = col ? v[r * ld + 2 * w + h * hd + j] : 0.0f;
            const float er = kal ? vr - ur : vr, ei = kal ? vi - ui : vi, delta = kal ? 1.0f : 0.0f;
            if (col && lane == 0) {
                d_v[r * ld + h * hd + j] = wr;
                d_v[r * ld + 2 * w + h * hd + j] = wi;
            }
            for (int k = 0; k < DELTA_ROWS; k++) {
                const i64 m = lane + 16 * k;
                if (m < hd && col) {
                    const float sp_r = lr[k] * pr[k] - li[k] * pi[k], sp_i = lr[k] * pi[k] + li[k] * pr[k];
                    const float gr = gam[k] * (rr[k] * er + ri[k] * ei) - delta * (sp_r * wr + sp_i * wi);
                    const float gi = gam[k] * (ri[k] * er - rr[k] * ei) - delta * (sp_i * wr - sp_r * wi);
                    red_k[j * hd + m] = norm * (-gr * ks[k] + gi * kc[k]);
                    dgk[k] = kr[k] * (rr[k] * er + ri[k] * ei) - ki[k] * (rr[k] * ei - ri[k] * er);
                    const float g_r = rr[k] - delta * (kr[k] * wr - ki[k] * wi), g_i = ri[k] - delta * (kr[k] * wi + ki[k] * wr);
                    dl_r[k] = g_r * pr[k] + g_i * pi[k];
                    dl_i[k] = g_i * pr[k] - g_r * pi[k];
                    if (!sel) {
                        gl_r[k] += dl_r[k];
                        gl_i[k] += dl_i[k];
                    }
                    fr[k] = lr[k] * g_r + li[k] * g_i;
                    fi[k] = lr[k] * g_i - li[k] * g_r;
                }
            }
            __syncthreads();
            if (tid < hd) {
                float a = 0.0f;
                for (i64 jj = 0; jj < hd; jj++) a += red_q[jj * hd + tid];
                d_theta[r * ld + h * hd + tid] = a;
            } else if (tid < 2 * hd) {
                float a = 0.0f;
                for (i64 jj = 0; jj < hd; jj++) a += red_k[jj * hd + tid - hd];
                d_theta[r * ld + w + h * hd + tid - hd] = a;
            }
            __syncthreads();
            if (sel || kal) {
                for (int k = 0; k < DELTA_ROWS; k++) {
                    const i64 m = lane + 16 * k;
                    if (m < hd && col) {
                        red_q[j * hd + m] = sel ? dl_r[k] : dgk[k];
                        red_k[j * hd + m] = dl_i[k];
                    }
                }
                __syncthreads();
                float part = 0.0f;
                if (tid < hd) {
                    const i64 m = tid, cc = h * hd + m;
                    float g1 = 0.0f, g2 = 0.0f;
                    for (i64 jj = 0; jj < hd; jj++) {
                        g1 += red_q[jj * hd + m];
                        g2 += red_k[jj * hd + m];
                    }
                    if (sel) {
                        const float alpha = theta[r * ld + 2 * w + cc], omega = theta[r * ld + 3 * w + cc];
                        const float ga = params[decay_off + 2 * w + cc], gb = params[decay_off + 3 * w + cc];
                        const float pre = params[decay_off + cc] + ga * alpha, ang = params[decay_off + w + cc] + gb * omega;
                        const float rad = delta_sigmoid(pre);
                        float as, ac;
                        sincosf(ang, &as, &ac);
                        const float dpre = rad * (1.0f - rad) * (g1 * ac + g2 * as);
                        const float dang = rad * (-g1 * as + g2 * ac);
                        d_theta[r * ld + 2 * w + cc] = dpre * ga;
                        d_theta[r * ld + 3 * w + cc] = dang * gb;
                        acc_a += dpre;
                        acc_b += dang;
                        acc_ga += dpre * alpha;
                        acc_gb += dang * omega;
                    } else {
                        // Kalman: g1 = dg of feature m.
                        const float pp = kp[t * hd + m];
                        part = dp_carry * (1.0f - 2.0f * pp / (hdf * dd)) + g1 / dd;
                        red_b[m] = dp_carry * pp * pp / (hdf * dd * dd) - g1 * pp / (dd * dd);
                    }
                }
                __syncthreads();
                if (kal && tid < hd) {
                    const i64 m = tid, cc = h * hd + m;
                    float d_d = 0.0f;
                    for (i64 mm = 0; mm < hd; mm++) d_d += red_b[mm];
                    const float dpp = part + d_d / hdf;
                    const float pprev = t > 0 ? kp[(t - 1) * hd + m] - kp[(t - 1) * hd + m] * kp[(t - 1) * hd + m] / (hdf * kd[t - 1]) : 1.0f;
                    const float rad = delta_sigmoid(params[decay_off + cc]);
                    acc_rho += dpp * pprev;
                    acc_q += dpp;
                    dp_carry = rad * rad * dpp;
                    if (m == 0) d_theta[r * ld + 3 * w + h * hd] = d_d * delta_sigmoid(theta[r * ld + 3 * w + h * hd]);
                }
                __syncthreads();
            }
        }
    }
    // Decay-parameter gradients.
    if (!sel) {
        for (int k = 0; k < DELTA_ROWS; k++) {
            const i64 m = lane + 16 * k;
            if (m < hd && col) {
                red_q[j * hd + m] = gl_r[k];
                red_k[j * hd + m] = gl_i[k];
            }
        }
    }
    __syncthreads();
    if (tid < hd) {
        const i64 m = tid, cc = h * hd + m;
        if (sel) {
            atomicAdd(grads + decay_off + cc, acc_a);
            atomicAdd(grads + decay_off + w + cc, acc_b);
            atomicAdd(grads + decay_off + 2 * w + cc, acc_ga);
            atomicAdd(grads + decay_off + 3 * w + cc, acc_gb);
        } else {
            float gr = 0.0f, gi = 0.0f;
            for (i64 jj = 0; jj < hd; jj++) {
                gr += red_q[jj * hd + m];
                gi += red_k[jj * hd + m];
            }
            const float rad = delta_sigmoid(params[decay_off + cc]), ang = params[decay_off + w + cc];
            const float er = cosf(ang), ei = sinf(ang);
            float da = rad * (1.0f - rad) * (gr * er + gi * ei);
            const float db = rad * (gr * -ei + gi * er);
            if (kal) {
                const float eq = __expf(params[decay_off + 2 * w + cc]);
                const float q = (1.0f - rad * rad) * eq;
                da += (acc_rho - acc_q * eq) * 2.0f * rad * rad * (1.0f - rad);
                atomicAdd(grads + decay_off + 2 * w + cc, acc_q * q);
            }
            atomicAdd(grads + decay_off + cc, da);
            atomicAdd(grads + decay_off + w + cc, db);
        }
    }
}
