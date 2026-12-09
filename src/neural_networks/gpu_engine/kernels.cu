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

// ── Bayes recurrence (complex linear attention with forgetting) ──
// One block per (sequence, head), one thread per value channel j (blockDim = hd <= BAYES_MAX). Thread j keeps the
// column S[:, j] of the state; the features of step t are computed once per block in shared memory (thread m: φ[m]).

#define BAYES_MAX 128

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

extern "C" __global__ void bayes_scan(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, float* out, float* states) {
    __shared__ float qr_s[BAYES_MAX], qi_s[BAYES_MAX], kr_s[BAYES_MAX], ki_s[BAYES_MAX], lr_s[BAYES_MAX], li_s[BAYES_MAX];
    i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    i64 chunks = (seq_len + chunk - 1) / chunk;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr_s[j], &li_s[j]);
    float sr[BAYES_MAX], si[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { sr[m] = 0.0f; si[m] = 0.0f; }
    for (i64 t = 0; t < seq_len; t++) {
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
        if ((t + 1) % chunk == 0 || t == seq_len - 1) {
            float* st = states + (((bh * hd + j) * chunks + t / chunk) * hd) * 2;
            for (i64 m = 0; m < hd; m++) { st[2 * m] = sr[m]; st[2 * m + 1] = si[m]; }
        }
    }
}

// Same blocks: chunks from the last to the first; within a chunk the states are recomputed from the checkpoint of the
// previous chunk into this thread's scratch, then walked backwards with R_t = conj(λ) R_{t+1} + dN_t φq_t.
extern "C" __global__ void bayes_scan_backward(const float* theta, const float* v, i64 ld, i64 seq_len, i64 heads, i64 hd, i64 chunk, const float* params, i64 decay_off, const float* d_out, const float* states, float* scratch, float* d_theta, float* d_v, float* grads) {
    __shared__ float qr_s[BAYES_MAX], qi_s[BAYES_MAX], kr_s[BAYES_MAX], ki_s[BAYES_MAX], lr_s[BAYES_MAX], li_s[BAYES_MAX];
    // Per-warp partial sums of dφq, dφk (re, im) per feature, summed by thread m after each step.
    __shared__ float part[4][BAYES_MAX / 32][BAYES_MAX];
    i64 bh = blockIdx.x, s = bh / heads, h = bh % heads, j = threadIdx.x, w = heads * hd;
    i64 chunks = (seq_len + chunk - 1) / chunk;
    int lanes = blockDim.x < 32 ? blockDim.x : 32, warp = threadIdx.x / 32, warps = (blockDim.x + 31) / 32;
    unsigned mask = lanes == 32 ? 0xffffffffu : ((1u << lanes) - 1u);
    bool lead = (threadIdx.x % 32) == 0;
    bayes_lambda(params, decay_off, w, h * hd + j, &lr_s[j], &li_s[j]);
    float rr[BAYES_MAX], ri[BAYES_MAX], dlr[BAYES_MAX], dli[BAYES_MAX], sr[BAYES_MAX], si[BAYES_MAX];
    for (i64 m = 0; m < hd; m++) { rr[m] = 0.0f; ri[m] = 0.0f; dlr[m] = 0.0f; dli[m] = 0.0f; }
    float* my = scratch + (bh * hd + j) * chunk * hd * 2;
    for (i64 c = chunks - 1; c >= 0; c--) {
        i64 start = c * chunk, end = start + chunk < seq_len ? start + chunk : seq_len;
        const float* init = c > 0 ? states + (((bh * hd + j) * chunks + c - 1) * hd) * 2 : 0;
        for (i64 m = 0; m < hd; m++) { sr[m] = init ? init[2 * m] : 0.0f; si[m] = init ? init[2 * m + 1] : 0.0f; }
        for (i64 t = start; t < end; t++) {
            i64 r = s * seq_len + t;
            __syncthreads();
            float tk = theta[r * ld + w + h * hd + j];
            kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
            __syncthreads();
            float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
            float* cur = my + (t - start) * hd * 2;
            for (i64 m = 0; m < hd; m++) {
                float a = lr_s[m] * sr[m] - li_s[m] * si[m] + kr_s[m] * vr - ki_s[m] * vi;
                float b = lr_s[m] * si[m] + li_s[m] * sr[m] + kr_s[m] * vi + ki_s[m] * vr;
                sr[m] = a; si[m] = b; cur[2 * m] = a; cur[2 * m + 1] = b;
            }
        }
        for (i64 t = end - 1; t >= start; t--) {
            i64 r = s * seq_len + t;
            __syncthreads();
            float tq = theta[r * ld + h * hd + j], tk = theta[r * ld + w + h * hd + j];
            qr_s[j] = cosf(tq); qi_s[j] = sinf(tq); kr_s[j] = cosf(tk); ki_s[j] = sinf(tk);
            __syncthreads();
            float gr = d_out[r * ld + h * hd + j], gi = d_out[r * ld + 2 * w + h * hd + j];
            float vr = v[r * ld + h * hd + j], vi = v[r * ld + 2 * w + h * hd + j];
            const float* cur = my + (t - start) * hd * 2;
            const float* prev = t > start ? my + (t - start - 1) * hd * 2 : init;
            float dvr = 0.0f, dvi = 0.0f;
            for (i64 m = 0; m < hd; m++) {
                float nr = lr_s[m] * rr[m] + li_s[m] * ri[m] + gr * qr_s[m] - gi * qi_s[m];
                float ni = lr_s[m] * ri[m] - li_s[m] * rr[m] + gr * qi_s[m] + gi * qr_s[m];
                rr[m] = nr; ri[m] = ni;
                float csr = cur[2 * m], csi = cur[2 * m + 1];
                float a0 = bayes_warp_sum(gr * csr + gi * csi, mask, lanes);
                float a1 = bayes_warp_sum(gr * csi - gi * csr, mask, lanes);
                float a2 = bayes_warp_sum(nr * vr + ni * vi, mask, lanes);
                float a3 = bayes_warp_sum(ni * vr - nr * vi, mask, lanes);
                if (lead) { part[0][warp][m] = a0; part[1][warp][m] = a1; part[2][warp][m] = a2; part[3][warp][m] = a3; }
                dvr += nr * kr_s[m] + ni * ki_s[m];
                dvi += ni * kr_s[m] - nr * ki_s[m];
                if (prev) {
                    float pr = prev[2 * m], pi = prev[2 * m + 1];
                    dlr[m] += nr * pr + ni * pi;
                    dli[m] += ni * pr - nr * pi;
                }
            }
            d_v[r * ld + h * hd + j] = dvr;
            d_v[r * ld + 2 * w + h * hd + j] = dvi;
            __syncthreads();
            float dqr = 0.0f, dqi = 0.0f, dkr = 0.0f, dki = 0.0f;
            for (int k = 0; k < warps; k++) { dqr += part[0][k][j]; dqi += part[1][k][j]; dkr += part[2][k][j]; dki += part[3][k][j]; }
            d_theta[r * ld + h * hd + j] = -dqr * qi_s[j] + dqi * qr_s[j];
            d_theta[r * ld + w + h * hd + j] = -dkr * ki_s[j] + dki * kr_s[j];
        }
    }
    for (i64 m = 0; m < hd; m++) {
        i64 c = h * hd + m;
        float rd = sigmoid_f(params[decay_off + c]), b = params[decay_off + w + c];
        float er = cosf(b), ei = sinf(b);
        atomicAdd(grads + decay_off + c, rd * (1.0f - rd) * (dlr[m] * er + dli[m] * ei));
        atomicAdd(grads + decay_off + w + c, rd * (-dlr[m] * ei + dli[m] * er));
    }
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
