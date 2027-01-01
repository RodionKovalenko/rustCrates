//! CUDA implementation of the engine operations: cuBLAS GEMMs (f32, or f16 inputs with f32 accumulation on the
//! tensor cores) and the kernels of `kernels.cu`, compiled with NVRTC when the backend is created (no nvcc at build
//! time). Buffers stay on the GPU; only token ids go up and scalars (loss, norms) come down.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::cublas::result::{gemm_ex, gemm_strided_batched_ex};
use cudarc::cublas::safe::CudaBlas;
use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
use cudarc::driver::safe::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

use super::backend::{Rope, Backend, Gemm, PyramidExt, DISTILL_FLOOR};

pub const KERNELS: &str = include_str!("kernels.cu");

pub(crate) const KERNEL_NAMES: &[&str] = &[
    "fill", "copy", "axpy", "scale", "sum_squares", "to_half", "build_block", "fold_block_grad", "add_row_vector", "column_sums", "layer_norm",
    "layer_norm_backward", "rope_to_heads", "rope_from_heads", "softmax_window", "softmax_window_backward", "softmax_band", "normalize_window", "normalize_window_backward", "attention_distill", "hedgehog_features", "hedgehog_features_backward", "attention_residual", "real_part_scaled",
    "gated", "gated_backward", "leaky_residual", "leaky_residual_backward", "cross_entropy", "distill_cross_entropy", "embed", "embed_backward", "adamw",
    "rms_norm", "rms_norm_backward", "swiglu", "swiglu_backward", "rope_rows", "wavelet_conv", "wavelet_conv_backward_input", "wavelet_conv_backward_taps",
    "wavelet_conv_backward_gates", "head_norm", "head_norm_backward", "phase_rotate", "bayes_fwd_local", "bayes_fwd_carry", "bayes_fwd_start", "bayes_bwd_local", "bayes_bwd_carry", "bayes_bwd_chunks", "bayes_delta_fwd", "bayes_delta_bwd", "bayes_gen_fwd", "bayes_gen_bwd", "pyramid_build_level", "pyramid_build_level_backward", "pyramid_tile_fwd", "pyramid_tile_bwd",
    "group_member_logits", "group_member_dx", "group_member_grads",
];

const THREADS: u32 = 256;
const PARTIAL_BLOCKS: u32 = 1024;

/// Compiles the kernels to PTX (also usable without a GPU, e.g. to check the source).
pub fn compile_kernels() -> Result<cudarc::nvrtc::Ptx, String> {
    compile_ptx_with_opts(KERNELS, CompileOptions { use_fast_math: Some(false), ..Default::default() }).map_err(|e| format!("{e:?}"))
}

/// GEMM precision: f32, or f16 inputs (converted on the fly) with f32 accumulation and f32 output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    F16,
}

struct Scratch {
    floats: CudaSlice<f32>,
    halves_a: CudaSlice<u16>,
    halves_b: CudaSlice<u16>,
    partial: CudaSlice<f32>,
    flag: CudaSlice<i32>,
}

pub struct CudaBackend {
    pub stream: Arc<CudaStream>,
    blas: CudaBlas,
    functions: HashMap<&'static str, CudaFunction>,
    pub precision: Precision,
    scratch: RefCell<Scratch>,
}

fn grid(n: usize) -> LaunchConfig {
    let blocks = n.div_ceil(THREADS as usize).clamp(1, 65_535) as u32;
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

/// The tiled pyramid kernels (kernels.cu, PT_*): tiles of 16 queries, head_dim at most 64 (128 floats per row in
/// shared memory), fewer than 24 pyramid levels.
const PYRAMID_TILE: usize = 16;
fn pyramid_launch(rows: usize, seq_len: usize, heads: usize, hd: usize) -> LaunchConfig {
    let levels = (usize::BITS - seq_len.leading_zeros()) as usize;
    assert!(2 * hd <= 128 && levels < 24, "pyramid attention: head_dim at most 64 and fewer than 24 levels");
    let tiles = (rows / seq_len) * seq_len.div_ceil(PYRAMID_TILE) * heads;
    LaunchConfig { grid_dim: (tiles as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

fn per_row(rows: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
}

fn op(transposed: bool) -> cublasOperation_t {
    if transposed {
        cublasOperation_t::CUBLAS_OP_T
    } else {
        cublasOperation_t::CUBLAS_OP_N
    }
}

impl CudaBackend {
    pub fn new(device: usize, precision: Precision) -> Result<Self, String> {
        // cudarc panics on the first call into a library it cannot load: check the driver and cuBLAS first.
        if !unsafe { cudarc::driver::sys::is_culib_present() && cudarc::cublas::sys::is_culib_present() } {
            return Err("CUDA driver / cuBLAS library not found".into());
        }
        let ctx = CudaContext::new(device).map_err(|e| format!("CUDA init: {e:?}"))?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(|e| format!("cuBLAS init: {e:?}"))?;
        let ptx = compile_kernels()?;
        let module = ctx.load_module(ptx).map_err(|e| format!("loading the kernels: {e:?}"))?;
        let mut functions = HashMap::new();
        for name in KERNEL_NAMES {
            functions.insert(*name, module.load_function(name).map_err(|e| format!("kernel {name}: {e:?}"))?);
        }
        let scratch = Scratch {
            floats: stream.alloc_zeros(1).map_err(|e| format!("{e:?}"))?,
            halves_a: stream.alloc_zeros(1).map_err(|e| format!("{e:?}"))?,
            halves_b: stream.alloc_zeros(1).map_err(|e| format!("{e:?}"))?,
            partial: stream.alloc_zeros(PARTIAL_BLOCKS as usize).map_err(|e| format!("{e:?}"))?,
            flag: stream.alloc_zeros(1).map_err(|e| format!("{e:?}"))?,
        };
        Ok(Self { stream, blas, functions, precision, scratch: RefCell::new(scratch) })
    }

    pub fn device_name(&self) -> String {
        self.stream.context().name().unwrap_or_else(|_| "?".into())
    }

    fn f(&self, name: &str) -> &CudaFunction {
        &self.functions[name]
    }

    pub fn synchronize(&self) {
        self.stream.synchronize().expect("CUDA synchronize");
    }

    fn ensure<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&self, buf: &mut CudaSlice<T>, len: usize) {
        if buf.len() < len {
            *buf = self.stream.alloc_zeros(len).expect("CUDA alloc");
        }
    }

    /// Converts `src[off .. off + len]` to f16 into `dst`.
    fn to_half(&self, src: &CudaSlice<f32>, off: usize, len: usize, dst: &mut CudaSlice<u16>) {
        self.ensure(dst, len);
        let (off, n) = (off as i64, len as i64);
        unsafe { self.stream.launch_builder(self.f("to_half")).arg(src).arg(&off).arg(dst).arg(&n).launch(grid(len)) }.expect("to_half");
    }
}

/// First and one-past-last float an operand of a GEMM touches.
fn extent(off: usize, ld: usize, rows: usize, cols: usize, transposed: bool, batch: usize, stride: usize) -> (usize, usize) {
    let (stored_rows, stored_cols) = if transposed { (cols, rows) } else { (rows, cols) };
    (off, off + (batch - 1) * stride + (stored_rows - 1) * ld + stored_cols)
}

impl Backend for CudaBackend {
    type Buf = CudaSlice<f32>;
    type Ids = CudaSlice<u32>;

    fn zeros(&self, len: usize) -> CudaSlice<f32> {
        self.stream.alloc_zeros(len.max(1)).expect("CUDA alloc")
    }
    fn upload(&self, data: &[f32]) -> CudaSlice<f32> {
        self.stream.clone_htod(data).expect("upload")
    }
    fn download(&self, buf: &CudaSlice<f32>) -> Vec<f32> {
        let mut out = vec![0.0f32; buf.len()];
        self.stream.memcpy_dtoh(buf, &mut out).expect("download");
        out
    }
    fn upload_ids(&self, ids: &[u32]) -> CudaSlice<u32> {
        self.stream.clone_htod(ids).expect("upload ids")
    }
    fn len(&self, buf: &CudaSlice<f32>) -> usize {
        buf.len()
    }

    fn fill(&self, buf: &mut CudaSlice<f32>, off: usize, len: usize, value: f32) {
        let (off, n) = (off as i64, len as i64);
        unsafe { self.stream.launch_builder(self.f("fill")).arg(buf).arg(&off).arg(&n).arg(&value).launch(grid(len)) }.expect("fill");
    }
    fn copy(&self, src: &CudaSlice<f32>, src_off: usize, dst: &mut CudaSlice<f32>, dst_off: usize, len: usize) {
        let (so, d_o, n) = (src_off as i64, dst_off as i64, len as i64);
        unsafe { self.stream.launch_builder(self.f("copy")).arg(src).arg(&so).arg(dst).arg(&d_o).arg(&n).launch(grid(len)) }.expect("copy");
    }
    fn axpy(&self, alpha: f32, src: &CudaSlice<f32>, dst: &mut CudaSlice<f32>, len: usize) {
        let n = len as i64;
        unsafe { self.stream.launch_builder(self.f("axpy")).arg(&alpha).arg(src).arg(dst).arg(&n).launch(grid(len)) }.expect("axpy");
    }
    fn scale(&self, buf: &mut CudaSlice<f32>, len: usize, alpha: f32) {
        let n = len as i64;
        unsafe { self.stream.launch_builder(self.f("scale")).arg(buf).arg(&n).arg(&alpha).launch(grid(len)) }.expect("scale");
    }

    fn sum_squares(&self, buf: &CudaSlice<f32>, len: usize) -> f64 {
        self.squares_and_finite(buf, len).0
    }
    fn all_finite(&self, buf: &CudaSlice<f32>, len: usize) -> bool {
        self.squares_and_finite(buf, len).1
    }

    fn gemm(&self, g: &Gemm, a: &CudaSlice<f32>, b: &CudaSlice<f32>, c: &mut CudaSlice<f32>) {
        // Row-major C = op(A) op(B) is column-major C^T = op(B)^T op(A)^T: swap the operands, keep the flags.
        let (alpha, beta) = (g.alpha, g.beta);
        let s = &self.stream;
        let mut scratch = self.scratch.borrow_mut();
        let (a_lo, a_hi) = extent(g.a_off, g.lda, g.m, g.k, g.trans_a, g.batch, g.stride_a);
        let (b_lo, b_hi) = extent(g.b_off, g.ldb, g.k, g.n, g.trans_b, g.batch, g.stride_b);
        assert!(a_hi <= a.len() && b_hi <= b.len(), "gemm operand out of bounds: {g:?}");
        let half = self.precision == Precision::F16;
        if half {
            let Scratch { halves_a, halves_b, .. } = &mut *scratch;
            self.to_half(a, a_lo, a_hi - a_lo, halves_a);
            self.to_half(b, b_lo, b_hi - b_lo, halves_b);
        }
        let (data_type, elem) = if half { (cudaDataType::CUDA_R_16F, 2u64) } else { (cudaDataType::CUDA_R_32F, 4u64) };
        let (a_rec, b_rec);
        let (a_ptr, b_ptr) = if half {
            let (pa, ra) = scratch.halves_a.device_ptr(s);
            let (pb, rb) = scratch.halves_b.device_ptr(s);
            (a_rec, b_rec) = (Some(ra), Some(rb));
            (pa + (g.a_off - a_lo) as u64 * elem, pb + (g.b_off - b_lo) as u64 * elem)
        } else {
            let (pa, ra) = a.device_ptr(s);
            let (pb, rb) = b.device_ptr(s);
            (a_rec, b_rec) = (Some(ra), Some(rb));
            (pa + g.a_off as u64 * elem, pb + g.b_off as u64 * elem)
        };
        let (c_base, c_rec) = c.device_ptr_mut(s);
        let c_ptr = c_base + g.c_off as u64 * 4;
        let handle = *self.blas.handle();
        let (m, n, k) = (g.m as i32, g.n as i32, g.k as i32);
        unsafe {
            if g.batch == 1 {
                gemm_ex(
                    handle,
                    op(g.trans_b),
                    op(g.trans_a),
                    n,
                    m,
                    k,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    data_type,
                    g.ldb as i32,
                    a_ptr as *const c_void,
                    data_type,
                    g.lda as i32,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    cudaDataType::CUDA_R_32F,
                    g.ldc as i32,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            } else {
                gemm_strided_batched_ex(
                    handle,
                    op(g.trans_b),
                    op(g.trans_a),
                    n,
                    m,
                    k,
                    &alpha as *const f32 as *const c_void,
                    b_ptr as *const c_void,
                    data_type,
                    g.ldb as i32,
                    g.stride_b as i64,
                    a_ptr as *const c_void,
                    data_type,
                    g.lda as i32,
                    g.stride_a as i64,
                    &beta as *const f32 as *const c_void,
                    c_ptr as *mut c_void,
                    cudaDataType::CUDA_R_32F,
                    g.ldc as i32,
                    g.stride_c as i64,
                    g.batch as i32,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            }
        }
        .unwrap_or_else(|e| panic!("cuBLAS GEMM failed ({e:?}): {g:?}"));
        drop((a_rec, b_rec, c_rec));
    }

    fn build_block(&self, params: &CudaSlice<f32>, re_off: usize, im_off: usize, k: usize, n: usize, out: &mut CudaSlice<f32>) {
        let (r, i, kk, nn) = (re_off as i64, im_off as i64, k as i64, n as i64);
        unsafe { self.stream.launch_builder(self.f("build_block")).arg(params).arg(&r).arg(&i).arg(&kk).arg(&nn).arg(out).launch(grid(4 * k * n)) }.expect("build_block");
    }

    fn fold_block_grad(&self, block_grad: &CudaSlice<f32>, k: usize, n: usize, grads: &mut CudaSlice<f32>, re_off: usize, im_off: usize) {
        let (kk, nn, r, i) = (k as i64, n as i64, re_off as i64, im_off as i64);
        unsafe { self.stream.launch_builder(self.f("fold_block_grad")).arg(block_grad).arg(&kk).arg(&nn).arg(grads).arg(&r).arg(&i).launch(grid(k * n)) }.expect("fold_block_grad");
    }

    fn add_row_vector(&self, y: &mut CudaSlice<f32>, rows: usize, cols: usize, params: &CudaSlice<f32>, off: usize) {
        let (r, c, o) = (rows as i64, cols as i64, off as i64);
        unsafe { self.stream.launch_builder(self.f("add_row_vector")).arg(y).arg(&r).arg(&c).arg(params).arg(&o).launch(grid(rows * cols)) }.expect("add_row_vector");
    }

    fn column_sums(&self, dy: &CudaSlice<f32>, rows: usize, cols: usize, grads: &mut CudaSlice<f32>, off: usize) {
        let (r, c, o) = (rows as i64, cols as i64, off as i64);
        unsafe { self.stream.launch_builder(self.f("column_sums")).arg(dy).arg(&r).arg(&c).arg(grads).arg(&o).launch(grid(cols)) }.expect("column_sums");
    }

    fn layer_norm(&self, x: &CudaSlice<f32>, rows: usize, w: usize, eps: f32, center: bool, params: &CudaSlice<f32>, gamma_off: usize, beta_off: usize, y: &mut CudaSlice<f32>, stats: &mut CudaSlice<f32>) {
        let (ww, g, b, ctr) = (w as i64, gamma_off as i64, beta_off as i64, center as i32);
        unsafe { self.stream.launch_builder(self.f("layer_norm")).arg(x).arg(&ww).arg(&eps).arg(&ctr).arg(params).arg(&g).arg(&b).arg(y).arg(stats).launch(per_row(rows)) }.expect("layer_norm");
    }

    fn layer_norm_backward(&self, x: &CudaSlice<f32>, stats: &CudaSlice<f32>, dy: &CudaSlice<f32>, rows: usize, w: usize, center: bool, params: &CudaSlice<f32>, gamma_off: usize, dx: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>, dgamma_off: usize, dbeta_off: usize) {
        assert_eq!(dbeta_off, dgamma_off + 2 * w, "gamma and beta must be adjacent");
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows * 4 * w);
        let (ww, g) = (w as i64, gamma_off as i64);
        let ctr = center as i32;
        unsafe { self.stream.launch_builder(self.f("layer_norm_backward")).arg(x).arg(stats).arg(dy).arg(&ww).arg(&ctr).arg(params).arg(&g).arg(dx).arg(&mut scratch.floats).launch(per_row(rows)) }.expect("layer_norm_backward");
        self.column_sums(&scratch.floats, rows, 4 * w, grads, dgamma_off);
    }

    fn rope_to_heads(&self, src: &CudaSlice<f32>, src_ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut CudaSlice<f32>) {
        let (ld, r, i, n, t, h, d) = (src_ld as i64, re_off as i64, im_off as i64, rows as i64, seq_len as i64, heads as i64, head_dim as i64);
        let (base, clamp) = (rope.base, rope.clamp as i32);
        unsafe { self.stream.launch_builder(self.f("rope_to_heads")).arg(src).arg(&ld).arg(&r).arg(&i).arg(&n).arg(&t).arg(&h).arg(&d).arg(&base).arg(&clamp).arg(dst).launch(grid(rows * heads * head_dim)) }.expect("rope_to_heads");
    }

    fn rope_from_heads(&self, src: &CudaSlice<f32>, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, dst: &mut CudaSlice<f32>, dst_ld: usize, re_off: usize, im_off: usize) {
        let (n, t, h, d, ld, r, i) = (rows as i64, seq_len as i64, heads as i64, head_dim as i64, dst_ld as i64, re_off as i64, im_off as i64);
        let (base, clamp) = (rope.base, rope.clamp as i32);
        unsafe { self.stream.launch_builder(self.f("rope_from_heads")).arg(src).arg(&n).arg(&t).arg(&h).arg(&d).arg(&base).arg(&clamp).arg(dst).arg(&ld).arg(&r).arg(&i).launch(grid(rows * heads * head_dim)) }.expect("rope_from_heads");
    }

    fn softmax_window(&self, s: &mut CudaSlice<f32>, groups: usize, t: usize, window: usize) {
        let (tt, ww) = (t as i64, window as i64);
        unsafe { self.stream.launch_builder(self.f("softmax_window")).arg(s).arg(&tt).arg(&ww).launch(per_row(groups * t)) }.expect("softmax_window");
    }

    fn softmax_band(&self, s: &mut CudaSlice<f32>, rows: usize, n: usize, t: usize, chunk: usize, window: usize) {
        let (nn, tt, cc, ww) = (n as i64, t as i64, chunk as i64, window as i64);
        unsafe { self.stream.launch_builder(self.f("softmax_band")).arg(s).arg(&nn).arg(&tt).arg(&cc).arg(&ww).launch(per_row(rows)) }.expect("softmax_band");
    }

    fn softmax_band_backward(&self, p: &CudaSlice<f32>, dp: &mut CudaSlice<f32>, rows: usize, n: usize) {
        let nn = n as i64;
        unsafe { self.stream.launch_builder(self.f("softmax_window_backward")).arg(p).arg(dp).arg(&nn).launch(per_row(rows)) }.expect("softmax_band_backward");
    }

    fn softmax_window_backward(&self, p: &CudaSlice<f32>, dp: &mut CudaSlice<f32>, groups: usize, t: usize) {
        let tt = t as i64;
        unsafe { self.stream.launch_builder(self.f("softmax_window_backward")).arg(p).arg(dp).arg(&tt).launch(per_row(groups * t)) }.expect("softmax_window_backward");
    }

    fn normalize_window(&self, s: &mut CudaSlice<f32>, groups: usize, t: usize, window: usize, eps: f32, sums: &mut CudaSlice<f32>) {
        let (tt, ww) = (t as i64, window as i64);
        unsafe { self.stream.launch_builder(self.f("normalize_window")).arg(s).arg(&tt).arg(&ww).arg(&eps).arg(sums).launch(per_row(groups * t)) }.expect("normalize_window");
    }

    fn normalize_window_backward(&self, p: &CudaSlice<f32>, sums: &CudaSlice<f32>, dp: &mut CudaSlice<f32>, groups: usize, t: usize, window: usize) {
        let (tt, ww) = (t as i64, window as i64);
        unsafe { self.stream.launch_builder(self.f("normalize_window_backward")).arg(p).arg(sums).arg(dp).arg(&tt).arg(&ww).launch(per_row(groups * t)) }.expect("normalize_window_backward");
    }

    fn attention_distill(&self, p: &CudaSlice<f32>, a: &CudaSlice<f32>, groups: usize, t: usize, window: usize, scale: f32, d_a: &mut CudaSlice<f32>) -> f64 {
        let rows = groups * t;
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows);
        let (tt, ww, floor) = (t as i64, window as i64, DISTILL_FLOOR);
        unsafe { self.stream.launch_builder(self.f("attention_distill")).arg(p).arg(a).arg(&tt).arg(&ww).arg(&scale).arg(&floor).arg(d_a).arg(&mut scratch.floats).launch(per_row(rows)) }.expect("attention_distill");
        let mut losses = vec![0.0f32; rows];
        self.stream.memcpy_dtoh(&scratch.floats.slice(0..rows), &mut losses).expect("download distillation losses");
        losses.iter().map(|l| *l as f64).sum()
    }

    fn hedgehog_features(&self, u: &CudaSlice<f32>, rows: usize, heads: usize, hd: usize, phi: &mut CudaSlice<f32>) {
        let (rh, h) = ((rows * heads) as i64, hd as i64);
        unsafe { self.stream.launch_builder(self.f("hedgehog_features")).arg(u).arg(&rh).arg(&h).arg(phi).launch(grid(rows * heads * 2)) }.expect("hedgehog_features");
    }

    fn hedgehog_features_backward(&self, phi: &CudaSlice<f32>, d_phi: &CudaSlice<f32>, rows: usize, heads: usize, hd: usize, d_u: &mut CudaSlice<f32>) {
        let (rh, h) = ((rows * heads) as i64, hd as i64);
        unsafe { self.stream.launch_builder(self.f("hedgehog_features_backward")).arg(phi).arg(d_phi).arg(&rh).arg(&h).arg(d_u).launch(grid(rows * heads * 2 * hd)) }.expect("hedgehog_features_backward");
    }

    fn attention_residual(&self, x: &CudaSlice<f32>, att: &CudaSlice<f32>, rows: usize, w: usize, beta: f32, y: &mut CudaSlice<f32>) {
        let (r, ww) = (rows as i64, w as i64);
        unsafe { self.stream.launch_builder(self.f("attention_residual")).arg(x).arg(att).arg(&r).arg(&ww).arg(&beta).arg(y).launch(grid(rows * 2 * w)) }.expect("attention_residual");
    }

    fn real_part_scaled(&self, dy: &CudaSlice<f32>, rows: usize, w: usize, beta: f32, out: &mut CudaSlice<f32>) {
        let (r, ww) = (rows as i64, w as i64);
        unsafe { self.stream.launch_builder(self.f("real_part_scaled")).arg(dy).arg(&r).arg(&ww).arg(&beta).arg(out).launch(grid(rows * w)) }.expect("real_part_scaled");
    }

    fn wavelet_conv(&self, v: &CudaSlice<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &CudaSlice<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&CudaSlice<f32>, usize)>, z: &mut CudaSlice<f32>) {
        let a = [ld, re_off, im_off, rows, seq_len, w].map(|x| x as i64);
        let (tr, ti, sc, tp) = (taps_re as i64, taps_im as i64, scales as i64, taps as i64);
        let (gbuf, gld, has) = (gates.map_or(params, |g| g.0), gates.map_or(0, |g| g.1) as i64, gates.is_some() as i32);
        unsafe { self.stream.launch_builder(self.f("wavelet_conv")).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(&a[5]).arg(params).arg(&tr).arg(&ti).arg(&sc).arg(&tp).arg(gbuf).arg(&gld).arg(&has).arg(z).launch(grid(rows * w)) }.expect("wavelet_conv");
    }

    fn wavelet_conv_backward_input(&self, dz: &CudaSlice<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &CudaSlice<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: Option<(&CudaSlice<f32>, usize)>, dv: &mut CudaSlice<f32>) {
        let a = [ld, re_off, im_off, rows, seq_len, w].map(|x| x as i64);
        let (tr, ti, sc, tp) = (taps_re as i64, taps_im as i64, scales as i64, taps as i64);
        let (gbuf, gld, has) = (gates.map_or(params, |g| g.0), gates.map_or(0, |g| g.1) as i64, gates.is_some() as i32);
        unsafe { self.stream.launch_builder(self.f("wavelet_conv_backward_input")).arg(dz).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(&a[5]).arg(params).arg(&tr).arg(&ti).arg(&sc).arg(&tp).arg(gbuf).arg(&gld).arg(&has).arg(dv).launch(grid(rows * w)) }.expect("wavelet_conv_backward_input");
    }

    fn wavelet_conv_backward_taps(&self, dz: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, scales: usize, taps: usize, gates: Option<(&CudaSlice<f32>, usize)>, grads: &mut CudaSlice<f32>, taps_re: usize, taps_im: usize) {
        let a = [ld, re_off, im_off, rows, seq_len, w].map(|x| x as i64);
        let (tp, tr, ti) = (taps as i64, taps_re as i64, taps_im as i64);
        let (gbuf, gld, has) = (gates.map_or(dz, |g| g.0), gates.map_or(0, |g| g.1) as i64, gates.is_some() as i32);
        // Chunks of 256 rows: enough blocks to fill the GPU, few atomics per tap.
        let chunk = 256usize;
        let config = LaunchConfig { grid_dim: ((scales * taps * w.div_ceil(THREADS as usize)) as u32, rows.div_ceil(chunk) as u32, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
        let rpc = chunk as i64;
        unsafe { self.stream.launch_builder(self.f("wavelet_conv_backward_taps")).arg(dz).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(&a[5]).arg(&tp).arg(&rpc).arg(gbuf).arg(&gld).arg(&has).arg(grads).arg(&tr).arg(&ti).launch(config) }.expect("wavelet_conv_backward_taps");
    }

    fn wavelet_conv_backward_gates(&self, dz: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, w: usize, params: &CudaSlice<f32>, taps_re: usize, taps_im: usize, scales: usize, taps: usize, gates: (&CudaSlice<f32>, usize), d_gates: &mut CudaSlice<f32>) {
        let a = [ld, re_off, im_off, rows, seq_len, w].map(|x| x as i64);
        let (tr, ti, sc, tp, gld) = (taps_re as i64, taps_im as i64, scales as i64, taps as i64, gates.1 as i64);
        unsafe { self.stream.launch_builder(self.f("wavelet_conv_backward_gates")).arg(dz).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(&a[5]).arg(params).arg(&tr).arg(&ti).arg(&sc).arg(&tp).arg(gates.0).arg(&gld).arg(d_gates).launch(per_row(rows)) }.expect("wavelet_conv_backward_gates");
    }

    fn head_norm(&self, x: &CudaSlice<f32>, rows: usize, heads: usize, hd: usize, eps: f32, params: &CudaSlice<f32>, scale: Option<usize>, y: &mut CudaSlice<f32>, stats: &mut CudaSlice<f32>) {
        let (h, d, so, has) = (heads as i64, hd as i64, scale.unwrap_or(0) as i64, scale.is_some() as i32);
        unsafe { self.stream.launch_builder(self.f("head_norm")).arg(x).arg(&h).arg(&d).arg(&eps).arg(params).arg(&so).arg(&has).arg(y).arg(stats).launch(per_row(rows * heads)) }.expect("head_norm");
    }

    fn head_norm_backward(&self, x: &CudaSlice<f32>, stats: &CudaSlice<f32>, dy: &CudaSlice<f32>, rows: usize, heads: usize, hd: usize, params: &CudaSlice<f32>, scale: Option<usize>, dx: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows * 2 * heads);
        let (h, d, so, has) = (heads as i64, hd as i64, scale.unwrap_or(0) as i64, scale.is_some() as i32);
        unsafe { self.stream.launch_builder(self.f("head_norm_backward")).arg(x).arg(stats).arg(dy).arg(&h).arg(&d).arg(params).arg(&so).arg(&has).arg(dx).arg(&mut scratch.floats).launch(per_row(rows * heads)) }.expect("head_norm_backward");
        if let Some(off) = scale {
            self.column_sums(&scratch.floats, rows, 2 * heads, grads, off);
        }
    }

    fn phase_rotate(&self, buf: &mut CudaSlice<f32>, ld: usize, re_off: usize, im_off: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, base: f32, sign: f32) {
        let a = [ld, re_off, im_off, rows, seq_len, heads, hd].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("phase_rotate")).arg(buf).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(&a[5]).arg(&a[6]).arg(&base).arg(&sign).launch(grid(rows * heads * hd)) }.expect("phase_rotate");
    }

    fn bayes_scan(&self, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, out: &mut CudaSlice<f32>, states: &mut CudaSlice<f32>, scratch: &mut CudaSlice<f32>) {
        assert!(hd <= 128, "bayes_scan: head_dim at most 128");
        let n_bh = rows / seq_len * heads;
        let blocks = LaunchConfig { grid_dim: ((n_bh * seq_len.div_ceil(chunk)) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off, n_bh].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("bayes_fwd_local")).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&mut *out).arg(&mut *scratch).launch(blocks) }.expect("bayes_fwd_local");
        unsafe { self.stream.launch_builder(self.f("bayes_fwd_carry")).arg(&a[6]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&*scratch).arg(&mut *states).launch(grid(n_bh * hd * hd)) }.expect("bayes_fwd_carry");
        unsafe { self.stream.launch_builder(self.f("bayes_fwd_start")).arg(theta).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&*states).arg(out).launch(blocks) }.expect("bayes_fwd_start");
    }

    fn bayes_scan_backward(&self, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, d_out: &CudaSlice<f32>, states: &CudaSlice<f32>, scratch: &mut CudaSlice<f32>, d_theta: &mut CudaSlice<f32>, d_v: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        assert!(hd <= 128 && (hd.is_power_of_two() || hd % 32 == 0), "bayes_scan_backward: head_dim at most 128, a power of two or a multiple of 32");
        let seqs = rows / seq_len;
        let n_bh = seqs * heads;
        let chunks = seq_len.div_ceil(chunk);
        let block = n_bh * chunks * hd * hd * 2;
        assert!(scratch.len() >= super::backend::bayes_scratch_len(seqs, heads, hd, seq_len, chunk), "bayes_scan_backward: scratch too small");
        let blocks = LaunchConfig { grid_dim: ((n_bh * chunks) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off, n_bh, block, block * (1 + chunk.div_ceil(super::backend::BAYES_SUB))].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("bayes_bwd_local")).arg(theta).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(d_out).arg(&mut *scratch).launch(blocks) }.expect("bayes_bwd_local");
        unsafe { self.stream.launch_builder(self.f("bayes_bwd_carry")).arg(&a[6]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&mut *scratch).launch(grid(n_bh * hd * hd)) }.expect("bayes_bwd_carry");
        unsafe { self.stream.launch_builder(self.f("bayes_bwd_chunks")).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(d_out).arg(states).arg(&mut *scratch).arg(&a[7]).arg(&a[8]).arg(d_theta).arg(d_v).arg(grads).launch(blocks) }.expect("bayes_bwd_chunks");
    }

    fn bayes_delta_scan(&self, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, out: &mut CudaSlice<f32>, states: &mut CudaSlice<f32>, _scratch: &mut CudaSlice<f32>) {
        assert!(hd <= 64 && hd % 2 == 0, "bayes_delta_scan: head_dim even and at most 64");
        let n_bh = rows / seq_len * heads;
        assert!(states.len() >= n_bh * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_delta_scan: states too small");
        let blocks = LaunchConfig { grid_dim: (n_bh as u32, 1, 1), block_dim: ((16 * hd) as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("bayes_delta_fwd")).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(out).arg(states).launch(blocks) }.expect("bayes_delta_fwd");
    }

    fn bayes_delta_scan_backward(&self, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, d_out: &CudaSlice<f32>, states: &CudaSlice<f32>, scratch: &mut CudaSlice<f32>, d_theta: &mut CudaSlice<f32>, d_v: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        assert!(hd <= 64 && hd % 2 == 0, "bayes_delta_scan_backward: head_dim even and at most 64");
        let n_bh = rows / seq_len * heads;
        // The recomputed states of one chunk per (sequence, head).
        assert!(scratch.len() >= n_bh * chunk * hd * hd * 2, "bayes_delta_scan_backward: scratch too small");
        let blocks = LaunchConfig { grid_dim: (n_bh as u32, 1, 1), block_dim: ((16 * hd) as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("bayes_delta_bwd")).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(d_out).arg(states).arg(&mut *scratch).arg(d_theta).arg(d_v).arg(grads).launch(blocks) }.expect("bayes_delta_bwd");
    }

    fn bayes_gen_scan(&self, mode: u32, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, out: &mut CudaSlice<f32>, states: &mut CudaSlice<f32>, _scratch: &mut CudaSlice<f32>) {
        assert!(hd <= 64 && hd % 2 == 0 && (mode == 1 || mode == 2), "bayes_gen_scan: head_dim even and at most 64, mode 1 or 2");
        let n_bh = rows / seq_len * heads;
        assert!(states.len() >= n_bh * seq_len.div_ceil(chunk) * hd * hd * 2, "bayes_gen_scan: states too small");
        let blocks = LaunchConfig { grid_dim: (n_bh as u32, 1, 1), block_dim: ((16 * hd) as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off].map(|x| x as i64);
        let mode = mode as i32;
        unsafe { self.stream.launch_builder(self.f("bayes_gen_fwd")).arg(&mode).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(out).arg(states).launch(blocks) }.expect("bayes_gen_fwd");
    }

    fn bayes_gen_scan_backward(&self, mode: u32, theta: &CudaSlice<f32>, v: &CudaSlice<f32>, ld: usize, rows: usize, seq_len: usize, heads: usize, hd: usize, chunk: usize, params: &CudaSlice<f32>, decay_off: usize, d_out: &CudaSlice<f32>, states: &CudaSlice<f32>, scratch: &mut CudaSlice<f32>, d_theta: &mut CudaSlice<f32>, d_v: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        assert!(hd <= 64 && hd % 2 == 0 && (mode == 1 || mode == 2), "bayes_gen_scan_backward: head_dim even and at most 64, mode 1 or 2");
        let n_bh = rows / seq_len * heads;
        assert!(scratch.len() >= n_bh * chunk * hd * hd * 2 + n_bh * seq_len * (hd + 1), "bayes_gen_scan_backward: scratch too small");
        let blocks = LaunchConfig { grid_dim: (n_bh as u32, 1, 1), block_dim: ((16 * hd) as u32, 1, 1), shared_mem_bytes: 0 };
        let a = [ld, seq_len, heads, hd, chunk, decay_off].map(|x| x as i64);
        let mode = mode as i32;
        unsafe { self.stream.launch_builder(self.f("bayes_gen_bwd")).arg(&mode).arg(theta).arg(v).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(d_out).arg(states).arg(&mut *scratch).arg(d_theta).arg(d_v).arg(grads).launch(blocks) }.expect("bayes_gen_bwd");
    }

    fn pyramid_build(&self, kh: &CudaSlice<f32>, qkv: &CudaSlice<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, _params: &CudaSlice<f32>, gate: Option<usize>, pk: &mut CudaSlice<f32>, pv: &mut CudaSlice<f32>) {
        assert!(gate.is_none(), "pyramid_gate: CPU only for now");
        let seqs = rows / seq_len;
        let mut level = 1;
        while seq_len >> level > 0 {
            let a = [seqs, seq_len, heads, hd, level].map(|x| x as i64);
            let n = seqs * (seq_len >> level) * 2 * heads * hd;
            unsafe { self.stream.launch_builder(self.f("pyramid_build_level")).arg(kh).arg(qkv).arg(&mut *pk).arg(&mut *pv).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).launch(grid(n)) }.expect("pyramid_build_level");
            level += 1;
        }
    }

    fn pyramid_attention(&self, qh: &CudaSlice<f32>, kh: &CudaSlice<f32>, qkv: &CudaSlice<f32>, pk: &CudaSlice<f32>, pv: &CudaSlice<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &CudaSlice<f32>, bias_off: usize, scale: f32, ext: PyramidExt, att: &mut CudaSlice<f32>, lse: &mut CudaSlice<f32>) {
        assert_eq!(PyramidExt { correction: None, ..ext }, PyramidExt::default(), "pyramid_refine / pyramid_detail_heads: CPU only for now");
        let corr = ext.correction.map_or(-1i64, |o| o as i64);
        let cfg = pyramid_launch(rows, seq_len, heads, hd);
        let a = [seq_len, heads, hd, window, blocks, bias_off].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("pyramid_tile_fwd")).arg(qh).arg(kh).arg(qkv).arg(pk).arg(pv).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&corr).arg(&scale).arg(att).arg(lse).launch(cfg) }.expect("pyramid_tile_fwd");
    }

    fn pyramid_attention_backward(&self, qh: &CudaSlice<f32>, kh: &CudaSlice<f32>, qkv: &CudaSlice<f32>, pk: &CudaSlice<f32>, pv: &CudaSlice<f32>, lse: &CudaSlice<f32>, att: &CudaSlice<f32>, d_att: &CudaSlice<f32>, rows: usize, seq_len: usize, heads: usize, hd: usize, window: usize, blocks: usize, params: &CudaSlice<f32>, bias_off: usize, scale: f32, ext: PyramidExt, d_qh: &mut CudaSlice<f32>, d_kh: &mut CudaSlice<f32>, d_qkv: &mut CudaSlice<f32>, d_pk: &mut CudaSlice<f32>, d_pv: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        assert_eq!(PyramidExt { correction: None, ..ext }, PyramidExt::default(), "pyramid_refine / pyramid_detail_heads: CPU only for now");
        let corr = ext.correction.map_or(-1i64, |o| o as i64);
        let cfg = pyramid_launch(rows, seq_len, heads, hd);
        let a = [seq_len, heads, hd, window, blocks, bias_off].map(|x| x as i64);
        unsafe { self.stream.launch_builder(self.f("pyramid_tile_bwd")).arg(qh).arg(kh).arg(qkv).arg(pk).arg(pv).arg(att).arg(lse).arg(d_att).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).arg(params).arg(&a[5]).arg(&corr).arg(&scale).arg(d_qh).arg(d_kh).arg(d_qkv).arg(d_pk).arg(d_pv).arg(grads).launch(cfg) }.expect("pyramid_tile_bwd");
    }

    fn pyramid_build_backward(&self, _kh: &CudaSlice<f32>, _qkv: &CudaSlice<f32>, _pk: &CudaSlice<f32>, _pv: &CudaSlice<f32>, _params: &CudaSlice<f32>, gate: Option<usize>, rows: usize, seq_len: usize, heads: usize, hd: usize, d_pk: &mut CudaSlice<f32>, d_pv: &mut CudaSlice<f32>, d_kh: &mut CudaSlice<f32>, d_qkv: &mut CudaSlice<f32>, _grads: &mut CudaSlice<f32>) {
        assert!(gate.is_none(), "pyramid_gate: CPU only for now");
        let seqs = rows / seq_len;
        let top = (1..).take_while(|&l| seq_len >> l > 0).last().unwrap_or(0);
        for level in (1..=top).rev() {
            let a = [seqs, seq_len, heads, hd, level].map(|x| x as i64);
            let n = seqs * (seq_len >> level) * 2 * heads * hd;
            unsafe { self.stream.launch_builder(self.f("pyramid_build_level_backward")).arg(&mut *d_pk).arg(&mut *d_pv).arg(&mut *d_kh).arg(&mut *d_qkv).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&a[3]).arg(&a[4]).launch(grid(n)) }.expect("pyramid_build_level_backward");
        }
    }

    fn group_member_logits(&self, x: &CudaSlice<f32>, row_off: usize, rows: usize, w: usize, params: &CudaSlice<f32>, emb_re: usize, emb_im: usize, bias: usize, groups: &CudaSlice<u32>, group: usize, vocab: usize, logits: &mut CudaSlice<f32>) {
        let a = [row_off, rows, w].map(|x| x as i64);
        let b = [emb_re, emb_im, bias].map(|x| x as i64);
        let (g, v) = (group as i64, vocab as i64);
        unsafe { self.stream.launch_builder(self.f("group_member_logits")).arg(x).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(params).arg(&b[0]).arg(&b[1]).arg(&b[2]).arg(groups).arg(&g).arg(&v).arg(logits).launch(grid(rows * group)) }.expect("group_member_logits");
    }

    fn group_member_logits_backward(&self, d_logits: &CudaSlice<f32>, x: &CudaSlice<f32>, row_off: usize, rows: usize, w: usize, params: &CudaSlice<f32>, emb_re: usize, emb_im: usize, bias: usize, groups: &CudaSlice<u32>, group: usize, vocab: usize, dx: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>) {
        let a = [row_off, rows, w].map(|x| x as i64);
        let b = [emb_re, emb_im, bias].map(|x| x as i64);
        let (g, v) = (group as i64, vocab as i64);
        unsafe { self.stream.launch_builder(self.f("group_member_dx")).arg(d_logits).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(params).arg(&b[0]).arg(&b[1]).arg(groups).arg(&g).arg(&v).arg(dx).launch(grid(rows * 2 * w)) }.expect("group_member_dx");
        unsafe { self.stream.launch_builder(self.f("group_member_grads")).arg(d_logits).arg(x).arg(&a[0]).arg(&a[1]).arg(&a[2]).arg(&b[0]).arg(&b[1]).arg(&b[2]).arg(groups).arg(&g).arg(&v).arg(grads).launch(grid(rows * group)) }.expect("group_member_grads");
    }

    fn rms_norm(&self, x: &CudaSlice<f32>, rows: usize, w: usize, eps: f32, params: &CudaSlice<f32>, gamma_off: usize, y: &mut CudaSlice<f32>, stats: &mut CudaSlice<f32>) {
        let (ww, g) = (w as i64, gamma_off as i64);
        unsafe { self.stream.launch_builder(self.f("rms_norm")).arg(x).arg(&ww).arg(&eps).arg(params).arg(&g).arg(y).arg(stats).launch(per_row(rows)) }.expect("rms_norm");
    }

    fn rms_norm_backward(&self, x: &CudaSlice<f32>, stats: &CudaSlice<f32>, dy: &CudaSlice<f32>, rows: usize, w: usize, params: &CudaSlice<f32>, gamma_off: usize, dx: &mut CudaSlice<f32>, grads: &mut CudaSlice<f32>, dgamma_off: usize) {
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows * w);
        let (ww, g) = (w as i64, gamma_off as i64);
        unsafe { self.stream.launch_builder(self.f("rms_norm_backward")).arg(x).arg(stats).arg(dy).arg(&ww).arg(params).arg(&g).arg(dx).arg(&mut scratch.floats).launch(per_row(rows)) }.expect("rms_norm_backward");
        self.column_sums(&scratch.floats, rows, w, grads, dgamma_off);
    }

    fn swiglu(&self, h: &CudaSlice<f32>, rows: usize, hidden: usize, g: &mut CudaSlice<f32>) {
        let (r, hh) = (rows as i64, hidden as i64);
        unsafe { self.stream.launch_builder(self.f("swiglu")).arg(h).arg(&r).arg(&hh).arg(g).launch(grid(rows * hidden)) }.expect("swiglu");
    }

    fn swiglu_backward(&self, h: &CudaSlice<f32>, dg: &CudaSlice<f32>, rows: usize, hidden: usize, dh: &mut CudaSlice<f32>) {
        let (r, hh) = (rows as i64, hidden as i64);
        unsafe { self.stream.launch_builder(self.f("swiglu_backward")).arg(h).arg(dg).arg(&r).arg(&hh).arg(dh).launch(grid(rows * hidden)) }.expect("swiglu_backward");
    }

    fn rope_rows(&self, src: &CudaSlice<f32>, src_ld: usize, src_off: usize, rows: usize, seq_len: usize, heads: usize, head_dim: usize, rope: Rope, sign: f32, dst: &mut CudaSlice<f32>, dst_ld: usize, dst_off: usize) {
        let (sl, so, n, t, h, d, dl, doff) = (src_ld as i64, src_off as i64, rows as i64, seq_len as i64, heads as i64, head_dim as i64, dst_ld as i64, dst_off as i64);
        let (base, clamp) = (rope.base, rope.clamp as i32);
        unsafe { self.stream.launch_builder(self.f("rope_rows")).arg(src).arg(&sl).arg(&so).arg(&n).arg(&t).arg(&h).arg(&d).arg(&base).arg(&clamp).arg(&sign).arg(dst).arg(&dl).arg(&doff).launch(grid(rows * heads * head_dim / 2)) }.expect("rope_rows");
    }

    fn gated(&self, h: &CudaSlice<f32>, rows: usize, hidden: usize, g: &mut CudaSlice<f32>) {
        let (r, hh) = (rows as i64, hidden as i64);
        unsafe { self.stream.launch_builder(self.f("gated")).arg(h).arg(&r).arg(&hh).arg(g).launch(grid(rows * hidden)) }.expect("gated");
    }

    fn gated_backward(&self, h: &CudaSlice<f32>, dg: &CudaSlice<f32>, rows: usize, hidden: usize, dh: &mut CudaSlice<f32>) {
        let (r, hh) = (rows as i64, hidden as i64);
        unsafe { self.stream.launch_builder(self.f("gated_backward")).arg(h).arg(dg).arg(&r).arg(&hh).arg(dh).launch(grid(rows * hidden)) }.expect("gated_backward");
    }

    fn leaky_residual(&self, o: &CudaSlice<f32>, x: &CudaSlice<f32>, rows: usize, w: usize, beta: f32, slope: f32, y: &mut CudaSlice<f32>) {
        let (r, ww) = (rows as i64, w as i64);
        unsafe { self.stream.launch_builder(self.f("leaky_residual")).arg(o).arg(x).arg(&r).arg(&ww).arg(&beta).arg(&slope).arg(y).launch(grid(rows * w)) }.expect("leaky_residual");
    }

    fn leaky_residual_backward(&self, o: &CudaSlice<f32>, dy: &CudaSlice<f32>, rows: usize, w: usize, beta: f32, slope: f32, d_o: &mut CudaSlice<f32>) {
        let (r, ww) = (rows as i64, w as i64);
        unsafe { self.stream.launch_builder(self.f("leaky_residual_backward")).arg(o).arg(dy).arg(&r).arg(&ww).arg(&beta).arg(&slope).arg(d_o).launch(grid(rows * w)) }.expect("leaky_residual_backward");
    }

    fn cross_entropy(&self, logits: &mut CudaSlice<f32>, rows: usize, vocab: usize, targets: &CudaSlice<u32>, t_off: usize, scale: f32) -> f64 {
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows);
        let (v, t) = (vocab as i64, t_off as i64);
        unsafe { self.stream.launch_builder(self.f("cross_entropy")).arg(logits).arg(&v).arg(targets).arg(&t).arg(&scale).arg(&mut scratch.floats).launch(per_row(rows)) }.expect("cross_entropy");
        let mut losses = vec![0.0f32; rows];
        self.stream.memcpy_dtoh(&scratch.floats.slice(0..rows), &mut losses).expect("download losses");
        losses.iter().map(|l| *l as f64).sum()
    }

    fn distill_cross_entropy(&self, logits: &mut CudaSlice<f32>, teacher: &CudaSlice<f32>, rows: usize, vocab: usize, targets: &CudaSlice<u32>, t_off: usize, scale: f32, alpha: f32) -> f64 {
        let mut scratch = self.scratch.borrow_mut();
        self.ensure(&mut scratch.floats, rows);
        let (v, t) = (vocab as i64, t_off as i64);
        unsafe { self.stream.launch_builder(self.f("distill_cross_entropy")).arg(logits).arg(teacher).arg(&v).arg(targets).arg(&t).arg(&scale).arg(&alpha).arg(&mut scratch.floats).launch(per_row(rows)) }.expect("distill_cross_entropy");
        let mut losses = vec![0.0f32; rows];
        self.stream.memcpy_dtoh(&scratch.floats.slice(0..rows), &mut losses).expect("download losses");
        losses.iter().map(|l| *l as f64).sum()
    }

    fn sibling(&self) -> Self {
        let blas = CudaBlas::new(self.stream.clone()).expect("cuBLAS init");
        let alloc = |n: usize| self.stream.alloc_zeros(n).expect("scratch");
        let scratch = Scratch { floats: alloc(1), halves_a: self.stream.alloc_zeros(1).expect("scratch"), halves_b: self.stream.alloc_zeros(1).expect("scratch"), partial: alloc(PARTIAL_BLOCKS as usize), flag: self.stream.alloc_zeros(1).expect("scratch") };
        Self { stream: self.stream.clone(), blas, functions: self.functions.clone(), precision: self.precision, scratch: RefCell::new(scratch) }
    }

    fn embed(&self, params: &CudaSlice<f32>, re_off: usize, im_off: usize, ids: &CudaSlice<u32>, ids_off: usize, rows: usize, w: usize, out: &mut CudaSlice<f32>) {
        let (r, i, io, n, ww) = (re_off as i64, im_off as i64, ids_off as i64, rows as i64, w as i64);
        unsafe { self.stream.launch_builder(self.f("embed")).arg(params).arg(&r).arg(&i).arg(ids).arg(&io).arg(&n).arg(&ww).arg(out).launch(grid(rows * w)) }.expect("embed");
    }

    fn embed_backward(&self, dx: &CudaSlice<f32>, ids: &CudaSlice<u32>, ids_off: usize, rows: usize, w: usize, grads: &mut CudaSlice<f32>, re_off: usize, im_off: usize) {
        let (io, n, ww, r, i) = (ids_off as i64, rows as i64, w as i64, re_off as i64, im_off as i64);
        unsafe { self.stream.launch_builder(self.f("embed_backward")).arg(dx).arg(ids).arg(&io).arg(&n).arg(&ww).arg(grads).arg(&r).arg(&i).launch(grid(rows * w)) }.expect("embed_backward");
    }

    fn adamw(&self, params: &mut CudaSlice<f32>, grads: &CudaSlice<f32>, m: &mut CudaSlice<f32>, v: &mut CudaSlice<f32>, len: usize, lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32, grad_scale: f32, step: u64) {
        let (c1, c2) = (1.0 - beta1.powi(step as i32), 1.0 - beta2.powi(step as i32));
        let n = len as i64;
        unsafe {
            self.stream
                .launch_builder(self.f("adamw"))
                .arg(params)
                .arg(grads)
                .arg(m)
                .arg(v)
                .arg(&n)
                .arg(&lr)
                .arg(&beta1)
                .arg(&beta2)
                .arg(&eps)
                .arg(&weight_decay)
                .arg(&grad_scale)
                .arg(&c1)
                .arg(&c2)
                .launch(grid(len))
        }
        .expect("adamw");
    }
}

impl CudaBackend {
    /// (sum of squares, all finite) of `buf[..len]`.
    fn squares_and_finite(&self, buf: &CudaSlice<f32>, len: usize) -> (f64, bool) {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { partial, flag, .. } = &mut *scratch;
        self.stream.memcpy_htod(&[0i32], flag).expect("reset flag");
        let n = len as i64;
        let cfg = LaunchConfig { grid_dim: (PARTIAL_BLOCKS, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.stream.launch_builder(self.f("sum_squares")).arg(buf).arg(&n).arg(&mut *partial).arg(&mut *flag).launch(cfg) }.expect("sum_squares");
        let mut sums = vec![0.0f32; PARTIAL_BLOCKS as usize];
        self.stream.memcpy_dtoh(&*partial, &mut sums).expect("download partial sums");
        let mut bad = [0i32];
        self.stream.memcpy_dtoh(&*flag, &mut bad).expect("download flag");
        (sums.iter().map(|v| *v as f64).sum(), bad[0] == 0)
    }
}
