//! rasenrt — a minimal autoregressive transformer inference loop.
//!
//! Pipeline: tokenize → prefill → decode loop → sample → detokenize.
//! One file, no backend abstraction: plain `ndarray` matmuls on CPU,
//! naive O(n²) attention with a preallocated KV cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ndarray::{
    s, Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2,
    ArrayViewMut3,
};
use rand::Rng;
use safetensors::tensor::{SafeTensors, TensorView};

/// Test-only allocation counter, so "zero allocs per token" claims are
/// counted, not inferred. Tests that read it must run single-threaded
/// (`--test-threads=1`) and snapshot tightly around the measured loop.
#[cfg(test)]
mod alloc_count {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub static ALLOCS: AtomicUsize = AtomicUsize::new(0);

    pub struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            System.alloc(layout)
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout)
        }
    }
    pub fn snapshot() -> usize {
        ALLOCS.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
#[global_allocator]
static GLOBAL: alloc_count::Counting = alloc_count::Counting;

// ---------------------------------------------------------------------------
// Config + weights
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize)]
struct Config {
    hidden_size: usize,
    #[allow(dead_code)]
    intermediate_size: usize, // inferred from tensor shapes at load; kept for validation
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    eos_token_id: u32,
    tie_word_embeddings: bool,
}

struct Layer {
    input_layernorm: Array1<f32>,
    q_proj: Array2<f32>,
    k_proj: Array2<f32>,
    v_proj: Array2<f32>,
    o_proj: Array2<f32>,
    post_attention_layernorm: Array1<f32>,
    gate_proj: Array2<f32>,
    up_proj: Array2<f32>,
    down_proj: Array2<f32>,
}

struct Model {
    config: Config,
    embed: Array2<f32>, // [vocab, hidden] — doubles as lm_head (tied embeddings)
    layers: Vec<Layer>,
    norm: Array1<f32>,
}

/// Convert raw safetensors bytes to f32 (BF16 is a 16-bit truncation of f32,
/// so loading is just `bits << 16`).
fn tensor_to_f32(t: &TensorView<'_>) -> Array2<f32> {
    let shape = t.shape();
    assert!(shape.len() <= 2, "expected 1-D or 2-D tensor, got {:?}", shape);
    let rows = if shape.len() == 2 { shape[0] } else { 1 };
    let cols = *shape.last().unwrap();
    let n = rows * cols;
    let data: Vec<f32> = match t.dtype() {
        safetensors::tensor::Dtype::BF16 => t
            .data()
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        safetensors::tensor::Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => panic!("unsupported dtype {other:?}"),
    };
    assert_eq!(data.len(), n);
    Array2::from_shape_vec((rows, cols), data).unwrap()
}

fn load_weights(model_dir: &Path) -> Model {
    let config: Config = serde_json::from_slice(
        &std::fs::read(model_dir.join("config.json")).expect("read config.json"),
    )
    .expect("parse config.json");

    let mut shards = vec![model_dir.join("model.safetensors")];
    if model_dir.join("model.safetensors.index.json").exists() {
        let index: serde_json::Value = serde_json::from_slice(
            &std::fs::read(model_dir.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        shards = index["weight_map"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| model_dir.join(v.as_str().unwrap()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
    }

    let mut tensors: HashMap<String, Array2<f32>> = HashMap::new();
    for shard in &shards {
        let bytes = std::fs::read(shard).expect("read safetensors shard");
        let st = SafeTensors::deserialize(&bytes).expect("parse safetensors");
        for (name, view) in st.tensors() {
            tensors.insert(name, tensor_to_f32(&view));
        }
    }

    fn take(tensors: &mut HashMap<String, Array2<f32>>, name: &str) -> Array2<f32> {
        tensors.remove(name).unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    let head = |l: usize, suffix: &str| format!("model.layers.{l}.{suffix}");
    let layers = (0..config.num_hidden_layers)
        .map(|l| Layer {
            input_layernorm: take(&mut tensors, &head(l, "input_layernorm.weight")).row(0).to_owned(),
            q_proj: take(&mut tensors, &head(l, "self_attn.q_proj.weight")),
            k_proj: take(&mut tensors, &head(l, "self_attn.k_proj.weight")),
            v_proj: take(&mut tensors, &head(l, "self_attn.v_proj.weight")),
            o_proj: take(&mut tensors, &head(l, "self_attn.o_proj.weight")),
            post_attention_layernorm: take(&mut tensors, &head(l, "post_attention_layernorm.weight"))
                .row(0)
                .to_owned(),
            gate_proj: take(&mut tensors, &head(l, "mlp.gate_proj.weight")),
            up_proj: take(&mut tensors, &head(l, "mlp.up_proj.weight")),
            down_proj: take(&mut tensors, &head(l, "mlp.down_proj.weight")),
        })
        .collect();

    let embed = take(&mut tensors, "model.embed_tokens.weight");
    if !config.tie_word_embeddings {
        tensors.remove("lm_head.weight"); // untied head not supported; see README
    }

    Model {
        config,
        embed,
        layers,
        norm: take(&mut tensors, "model.norm.weight").row(0).to_owned(),
    }
}

// ---------------------------------------------------------------------------
// KV cache — two growing arrays per layer, preallocated to max sequence length
// ---------------------------------------------------------------------------

struct Cache {
    k: Vec<Array3<f32>>, // [n_kv_heads, max_len, head_dim] per layer
    v: Vec<Array3<f32>>,
    len: usize, // positions written so far
}

impl Cache {
    fn new(model: &Model, max_len: usize) -> Self {
        let c = &model.config;
        let head_dim = c.hidden_size / c.num_attention_heads;
        let mk = |_| {
            Array3::<f32>::zeros((c.num_key_value_heads, max_len, head_dim))
        };
        Cache {
            k: (0..c.num_hidden_layers).map(mk).collect(),
            v: (0..c.num_hidden_layers).map(mk).collect(),
            len: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Forward pass: embed → N × (RMSNorm → attention → RMSNorm → MLP) → norm → logits
// ---------------------------------------------------------------------------

/// RMSNorm written into a caller-owned row: `out[i] = x[i] * (w[i] * scale)`.
///
/// `forward` already owns the destination (`h` rows, reused across
/// layers; the final norm reuses an `h` row too), so returning a fresh
/// `Array1` only bought an allocation plus a copy into `h` — 2 *
/// num_layers + 1 allocations of hidden_size f32 per decode token
/// (61 x 2,304 B at SmolLM2-135M shape: hidden 576, 30 layers), on the
/// path to zero allocation per token for small single-core devices.
/// The mean-square sum order and the multiply order `x * (w * scale)`
/// are unchanged, so results are bitwise identical to the allocating
/// version (asserted in tests, including strided views). `out` must
/// not alias `x` or `w` (in `forward` it never does: `h` vs `x`).
fn rms_norm_into(mut out: ArrayViewMut1<f32>, x: ArrayView1<f32>, w: ArrayView1<f32>, eps: f32) {
    assert_eq!(out.len(), x.len());
    assert_eq!(w.len(), x.len());
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    match (out.as_slice_mut(), x.as_slice(), w.as_slice()) {
        (Some(out), Some(x), Some(w)) => {
            for ((o, xi), wi) in out.iter_mut().zip(x).zip(w) {
                *o = *xi * (*wi * scale);
            }
        }
        _ => {
            for ((o, xi), wi) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
                *o = *xi * (*wi * scale);
            }
        }
    }
}

/// SwiGLU activation in place: `gate = silu(gate) * up`, elementwise.
///
/// `gate` is the gate_proj matmul output, owned by `forward` and dead
/// after this, so writing into it removes the two extra buffers the
/// old expression allocated per layer per token
/// (`gate.mapv(silu)` plus the `* up` product) and one pass over the
/// intermediate vector. The arithmetic order
/// `(v * (1 / (1 + exp(-v)))) * up` is preserved exactly, so results
/// are bitwise identical (asserted in tests).
fn silu_mul(mut gate: ArrayViewMut2<f32>, up: ArrayView2<f32>) {
    assert_eq!(gate.shape(), up.shape());
    match (gate.as_slice_mut(), up.as_slice()) {
        (Some(gate), Some(up)) => {
            for (g, u) in gate.iter_mut().zip(up) {
                let v = *g;
                *g = (v * (1.0 / (1.0 + (-v).exp()))) * *u;
            }
        }
        _ => {
            for (g, u) in gate.iter_mut().zip(up.iter()) {
                let v = *g;
                *g = (v * (1.0 / (1.0 + (-v).exp()))) * *u;
            }
        }
    }
}

/// Cos/sin pairs for positions `pos_start..pos_start + seq`, written
/// flat into caller-owned `out` as `[s * (head_dim / 2) + i]` for
/// channel pair `i` (only the first `seq * head_dim / 2` entries are
/// written; the rest is stale and ignored). The same values apply to
/// Q and K in every layer, so `forward` builds this once instead of
/// recomputing `powf`/`sin_cos` 2 * num_layers times per token. The
/// old form returned a fresh `Vec<Vec<(f32, f32)>>` per forward —
/// 1 + seq allocations (2 at decode `seq = 1`) — on top of the other
/// per-forward buffers `Scratch` now hoists. Values and their order
/// are unchanged, so results are bitwise identical.
fn rope_table_into(
    out: &mut [(f32, f32)],
    seq: usize,
    head_dim: usize,
    pos_start: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    assert!(out.len() >= seq * half, "rope scratch too small");
    for s in 0..seq {
        let pos = pos_start + s;
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
            out[s * half + i] = (pos as f32 * freq).sin_cos();
        }
    }
}

/// Allocating flat table, kept for tests/benchmarks that measure
/// against it; `forward` writes into `Scratch` via `rope_table_into`.
#[cfg(test)]
fn rope_table(seq: usize, head_dim: usize, pos_start: usize, theta: f32) -> Vec<(f32, f32)> {
    let mut table = vec![(0.0, 0.0); seq * (head_dim / 2)];
    rope_table_into(&mut table, seq, head_dim, pos_start, theta);
    table
}

/// In-place rotary position embedding on a [seq, n_heads, head_dim] tensor,
/// with the flat table from `rope_table_into`.
/// Rotates (x[i], x[i + head_dim/2]) pairs — the rotate-half convention.
fn rope(mut x: ArrayViewMut3<f32>, table: &[(f32, f32)]) {
    let (seq, _, head_dim) = x.dim();
    let half = head_dim / 2;
    for s in 0..seq {
        for i in 0..half {
            let (sin, cos) = table[s * half + i];
            for h in 0..x.dim().1 {
                let a = x[[s, h, i]];
                let b = x[[s, h, i + half]];
                x[[s, h, i]] = a * cos - b * sin;
                x[[s, h, i + half]] = a * sin + b * cos;
            }
        }
    }
}

/// Dot product, used for attention scores (`q · K[j]`, head_dim 64
/// at SmolLM2-135M shape, 30 layers × 9 heads × kv_len calls per
/// decode token).
///
/// The old form, `a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()`,
/// is a single sequential f32 accumulation: the compiler may not
/// reassociate floating-point addition, so the loop is bound by
/// add latency and cannot auto-vectorise. Two costs stack here:
/// ndarray's strided iterator (~45 ns/dot at head_dim 64 on the
/// bench VM vs ~25 ns for the same sequential sum over slices),
/// and the dependency chain itself (a slice-based sequential sum
/// is no faster than a slice iterator sum, ~1.00x). So the
/// contiguous fast path sums into 8 independent
/// lane accumulators over `chunks_exact(8)` and tree-combines
/// them, which lets the compiler emit packed multiply/add
/// (2× SSE/NEON vectors) and breaks the chain. Non-contiguous
/// views keep the old sequential iterator form.
///
/// Numerics: this is NOT bitwise identical to the sequential sum —
/// the addition order changes. Both are summation orders of the
/// same products, so the difference is bounded by the usual
/// summation error term, O(n · eps · Σ|xᵢ·yᵢ|) with eps = 2⁻²³;
/// in fact the lane order has a shorter worst-case chain
/// (n/8 sequential adds per lane + 3 tree levels) than the old
/// n-deep chain, so its worst-case error bound is smaller. Tests
/// assert the bound against the old implementation and an f64
/// reference. NaN inputs still yield NaN; length mismatch still
/// truncates to the shorter input, as `zip` did.
fn dot(a: ArrayView1<f32>, b: ArrayView1<f32>) -> f32 {
    match (a.as_slice(), b.as_slice()) {
        (Some(a), Some(b)) => {
            let n = a.len().min(b.len());
            let (a, b) = (&a[..n], &b[..n]);
            let mut acc = [0.0f32; 8];
            let mut ca = a.chunks_exact(8);
            let mut cb = b.chunks_exact(8);
            for (x, y) in (&mut ca).zip(&mut cb) {
                for i in 0..8 {
                    acc[i] += x[i] * y[i];
                }
            }
            let mut sum =
                ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
                sum += x * y;
            }
            sum
        }
        _ => a.iter().zip(b.iter()).map(|(x, y)| x * y).sum(),
    }
}

/// One attention head: softmax(q·K[0..upto] * scale) · V[0..upto],
/// written into `out` (length head_dim, overwritten).
///
/// The old inline version allocated three buffers per head per token
/// — a `scores` Vec, an `exps` Vec collected from it, and a zeroed
/// `out` Array1 that was then copied into `attn` — i.e. 3 * 9 heads
/// * 30 layers = 810 allocations per decode token at SmolLM2-135M
/// shape, before any arithmetic. Here scores are transformed into
/// exps in place in a caller-owned scratch Vec reused across heads
/// and layers, and the weighted V sum accumulates directly into the
/// caller's `attn` row segment. Arithmetic order is unchanged
/// (same max/exp/sum order, same j-outer accumulation), so results
/// are bitwise identical to the old form given the same `dot`
/// (asserted in tests).
fn attend_head(
    q_h: ArrayView1<f32>,
    k: ArrayView2<f32>, // [max_len, head_dim] for this KV head
    v: ArrayView2<f32>, // [max_len, head_dim] for this KV head
    upto: usize,
    scale: f32,
    scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    scratch.clear();
    for j in 0..upto {
        scratch.push(dot(q_h, k.row(j)) * scale);
    }
    let max = scratch.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for s in scratch.iter_mut() {
        *s = (*s - max).exp();
    }
    let sum: f32 = scratch.iter().sum();
    out.fill(0.0);
    for (j, e) in scratch.iter().enumerate() {
        let a = e / sum;
        for (o, vj) in out.iter_mut().zip(v.row(j).iter()) {
            *o += a * *vj;
        }
    }
}

/// Matmul written into caller-owned scratch: `out = a · b`.
///
/// `forward` reuses the same output buffers for every layer, so the
/// allocating `a.dot(&b)` form only bought a fresh buffer per matmul
/// — 7 per layer per token (q/k/v, the o_proj temporary, gate/up,
/// the down_proj temporary), i.e. 210 allocations per decode token
/// at SmolLM2-135M shape (30 layers), on the path to zero allocation
/// per token for small single-core devices. This is the same gemm
/// `dot` calls (`general_mat_mul` with alpha=1, beta=0), so results
/// are bitwise identical to the allocating form, including when the
/// scratch starts full of stale/NaN values: beta=0 overwrites, it
/// does not accumulate (asserted in tests). Note the gemm itself
/// still allocates one packing buffer per call (measured in tests),
/// which is why decode (`t = 1`) no longer routes through here —
/// see `proj_into`/`gemv_into` below; this remains the prefill
/// path. The o/mlp results still
/// land in a reused [t, d] temporary and are added into `x`
/// elementwise afterwards, rather than accumulating into `x` with
/// beta=1, so the residual-add arithmetic is unchanged too.
fn matmul_into(mut out: ArrayViewMut2<f32>, a: ArrayView2<f32>, b: ArrayView2<f32>) {
    ndarray::linalg::general_mat_mul(1.0, &a, &b, 0.0, &mut out);
}

/// Matrix-vector product into caller-owned scratch: `out = w · x`,
/// with `w` in its stored `[dout, din]` orientation (rows are output
/// features, each row contiguous in the loaded weights).
///
/// This is the decode (`t = 1`) shape of every projection in
/// `forward`. Routing it through the gemm (`matmul_into` on a
/// `[1, din]` matrix) makes ndarray allocate one packing buffer per
/// call — measured exactly in tests — i.e. 7 packing allocations per
/// layer per token, 210 per token at SmolLM2-135M shape (30 layers),
/// even though a single row needs no packing: each output is just `dot(w.row(i), x)`, reusing the
/// 8-lane `dot` above. This allocates nothing and touches each
/// weight exactly once, which is the access pattern a single-core
/// on-device decode wants anyway.
///
/// Numerics: NOT bitwise identical to the gemm. The products are the
/// same, but the summation order is `dot`'s lane order rather than
/// the gemm kernel's, so results differ by ordinary f32 summation
/// error, O(din · eps · Σ|wᵢ·xᵢ|) per output. Tests bound the
/// difference against both the gemm and an f64 reference; they do
/// not claim bitwise equality. `out` is fully overwritten.
fn gemv_into(mut out: ArrayViewMut1<f32>, w: ArrayView2<f32>, x: ArrayView1<f32>) {
    assert_eq!(out.len(), w.nrows());
    assert_eq!(x.len(), w.ncols());
    match (out.as_slice_mut(), w.as_slice(), x.as_slice()) {
        (Some(out), Some(w), Some(_)) if !x.is_empty() => {
            for (o, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
                *o = dot(ArrayView1::from(row), x);
            }
        }
        _ => {
            for (o, row) in out.iter_mut().zip(w.rows()) {
                *o = dot(row, x);
            }
        }
    }
}

/// One projection `out = a · wᵀ` into caller-owned scratch, with `w`
/// in stored `[dout, din]` orientation. Prefill (`t > 1`) keeps the
/// gemm exactly as before (bitwise unchanged); decode (`t = 1`)
/// takes the allocation-free `gemv_into` path instead of paying a
/// gemm packing allocation per projection. See `gemv_into` for the
/// numerics caveat: decode results differ from the gemm path by
/// summation-order error only, bounded in tests.
fn proj_into(mut out: ArrayViewMut2<f32>, a: ArrayView2<f32>, w: ArrayView2<f32>) {
    if a.nrows() == 1 {
        assert_eq!(out.shape(), [1, w.nrows()]);
        gemv_into(out.row_mut(0), w, a.row(0));
    } else {
        matmul_into(out, a, w.t());
    }
}

/// Caller-owned workspace for `forward`: every buffer a forward
/// pass needs, allocated once and reused for prefill and every
/// decode token.
///
/// Before this, `forward` allocated its fixed buffers fresh on
/// every call — counted exactly with the test allocator at 14
/// allocations per decode token (30-layer synthetic model): the
/// nested rope table (outer + 1 inner Vec at t = 1), `x`/`h`/`attn`,
/// the projection scratch `q`/`k`/`v`/`gate`/`up`/`tmp`, two
/// `scores` growth allocations (capacity 0 -> 4 -> 8 at that
/// test's KV length 5; more growth reallocations at longer
/// contexts), and the returned logits — plus zero-initialising all of
/// them, including the vocabulary-sized logits. That was the whole
/// remaining per-token allocation in `forward` after the t = 1 gemv
/// path removed the per-layer ones; `sample()`'s probs buffer is a
/// separate allocation, hoisted separately (open PR #6) and not
/// counted here.
///
/// `Scratch::new(model, max_t, max_len)` sizes rows for the largest
/// `tokens.len()` the caller will pass (the prompt length, for
/// prefill) and `scores` capacity for the longest KV length
/// (`max_len`, matching the `Cache`), so a reused `Scratch` makes
/// `forward` allocate none of its own buffers at any t — decode is
/// exactly 0 allocations, asserted in tests; prefill's only
/// remaining allocations are the t > 1 gemm's own packing buffer
/// per projection (7 per layer, also asserted), which is
/// prefill-only and unchanged. The cost is retention: the buffers
/// (bounded by `max_t` rows plus one logits vector) stay alive for
/// the whole generation instead of being freed per token, which is
/// the trade a small single-core device wants — bounded, attributable
/// memory and no allocator traffic or zeroing in the decode loop.
/// Every buffer is fully overwritten before it is read (`x` by the
/// embedding copy, `h` by rms_norm, `attn` re-zeroed per layer,
/// q/k/v/gate/up/tmp by proj_into, rope by rope_table_into,
/// `scores` cleared per head, logits by gemv_into), so stale values
/// from a previous token or a longer prefill cannot leak in —
/// asserted bitwise against a fresh `Scratch` in tests. Arithmetic
/// order is untouched, so logits/KV are bitwise identical to the
/// per-call-allocation version.
struct Scratch {
    rope: Vec<(f32, f32)>, // [max_t * head_dim / 2], flat
    x: Array2<f32>,        // [max_t, hidden]
    h: Array2<f32>,        // [max_t, hidden]
    attn: Array2<f32>,     // [max_t, hidden]
    scores: Vec<f32>,      // capacity max_len, cleared per head
    q: Array3<f32>,        // [max_t, n_heads, head_dim]
    k: Array3<f32>,        // [max_t, n_kv, head_dim]
    v: Array3<f32>,        // [max_t, n_kv, head_dim]
    gate: Array2<f32>,     // [max_t, intermediate]
    up: Array2<f32>,       // [max_t, intermediate]
    tmp: Array2<f32>,      // [max_t, hidden] o/mlp temporary
    logits: Array1<f32>,   // [vocab]
}

impl Scratch {
    fn new(model: &Model, max_t: usize, max_len: usize) -> Self {
        let c = &model.config;
        let d = c.hidden_size;
        let head_dim = d / c.num_attention_heads;
        // Sizes come from the config/first layer, as every layer of
        // a model shares these shapes; a layer with different
        // projection shapes would panic in proj_into instead of
        // silently working.
        let intermediate = model
            .layers
            .first()
            .map(|l| l.gate_proj.dim().0)
            .unwrap_or(d);
        Scratch {
            rope: vec![(0.0, 0.0); max_t * (head_dim / 2)],
            x: Array2::<f32>::zeros((max_t, d)),
            h: Array2::<f32>::zeros((max_t, d)),
            attn: Array2::<f32>::zeros((max_t, d)),
            scores: Vec::with_capacity(max_len),
            q: Array3::<f32>::zeros((max_t, c.num_attention_heads, head_dim)),
            k: Array3::<f32>::zeros((max_t, c.num_key_value_heads, head_dim)),
            v: Array3::<f32>::zeros((max_t, c.num_key_value_heads, head_dim)),
            gate: Array2::<f32>::zeros((max_t, intermediate)),
            up: Array2::<f32>::zeros((max_t, intermediate)),
            tmp: Array2::<f32>::zeros((max_t, d)),
            logits: Array1::<f32>::zeros(model.embed.nrows()),
        }
    }
}

/// One forward pass over `tokens` (prefill: the prompt; decode: one
/// token), appending K/V to `cache` and returning the logits in
/// `scratch` (borrowed — copy them if they must outlive the next
/// call). With a reused `Scratch` sized as documented there, decode
/// allocates nothing; see `Scratch` for the count it replaces.
fn forward<'a>(
    model: &Model,
    tokens: &[u32],
    cache: &mut Cache,
    scratch: &'a mut Scratch,
) -> &'a Array1<f32> {
    let c = &model.config;
    let t = tokens.len();
    let d = c.hidden_size;
    let n_heads = c.num_attention_heads;
    let n_kv = c.num_key_value_heads;
    let head_dim = d / n_heads;
    let pos = cache.len;
    assert!(pos + t <= cache.k[0].dim().1, "sequence longer than KV cache");
    assert!(t <= scratch.x.nrows(), "tokens longer than Scratch max_t");
    assert!(
        cache.k[0].dim().1 <= scratch.scores.capacity(),
        "Scratch scores capacity smaller than KV cache"
    );

    let Scratch {
        rope: rope_buf,
        x,
        h,
        attn,
        scores,
        q,
        k,
        v,
        gate,
        up,
        tmp,
        logits,
    } = scratch;
    rope_table_into(rope_buf, t, head_dim, pos, c.rope_theta);
    let rope_buf = &rope_buf[..t * (head_dim / 2)];

    // Views over the first t rows; rows beyond t hold stale values
    // from a longer earlier call and are never read.
    let mut x = x.slice_mut(s![..t, ..]);
    let mut h = h.slice_mut(s![..t, ..]);
    let mut attn = attn.slice_mut(s![..t, ..]);
    let mut gate = gate.slice_mut(s![..t, ..]);
    let mut up = up.slice_mut(s![..t, ..]);
    let mut tmp = tmp.slice_mut(s![..t, ..]);

    // embed
    for (i, &tok) in tokens.iter().enumerate() {
        x.row_mut(i).assign(&model.embed.row(tok as usize));
    }

    for (li, layer) in model.layers.iter().enumerate() {
        // --- attention block ---
        for i in 0..t {
            rms_norm_into(
                h.row_mut(i),
                x.row(i),
                layer.input_layernorm.view(),
                c.rms_norm_eps,
            );
        }
        proj_into(
            q.slice_mut(s![..t, .., ..])
                .into_shape_with_order((t, d))
                .unwrap(),
            h.view(),
            layer.q_proj.view(),
        );
        proj_into(
            k.slice_mut(s![..t, .., ..])
                .into_shape_with_order((t, n_kv * head_dim))
                .unwrap(),
            h.view(),
            layer.k_proj.view(),
        );
        proj_into(
            v.slice_mut(s![..t, .., ..])
                .into_shape_with_order((t, n_kv * head_dim))
                .unwrap(),
            h.view(),
            layer.v_proj.view(),
        );
        rope(q.slice_mut(s![..t, .., ..]), rope_buf);
        rope(k.slice_mut(s![..t, .., ..]), rope_buf);

        // write new k/v into the cache (positions pos..pos+t)
        for hh in 0..n_kv {
            for s in 0..t {
                cache.k[li]
                    .slice_mut(s![hh, pos + s, ..])
                    .assign(&k.slice(s![s, hh, ..]));
                cache.v[li]
                    .slice_mut(s![hh, pos + s, ..])
                    .assign(&v.slice(s![s, hh, ..]));
            }
        }

        // naive attention: every query attends to cache[0 .. pos+s].
        // The cache only holds positions <= the query's own, so no causal mask is needed.
        attn.fill(0.0);
        let group = n_heads / n_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        for s in 0..t {
            let upto = pos + s + 1;
            for hh in 0..n_heads {
                let kvh = hh / group;
                let mut row = attn.row_mut(s);
                let row = row.as_slice_mut().expect("attn row is contiguous");
                attend_head(
                    q.slice(s![s, hh, ..]),
                    cache.k[li].slice(s![kvh, .., ..]),
                    cache.v[li].slice(s![kvh, .., ..]),
                    upto,
                    scale,
                    scores,
                    &mut row[hh * head_dim..(hh + 1) * head_dim],
                );
            }
        }
        proj_into(tmp.view_mut(), attn.view(), layer.o_proj.view());
        x += &tmp;

        // --- MLP block (SwiGLU) ---
        for i in 0..t {
            rms_norm_into(
                h.row_mut(i),
                x.row(i),
                layer.post_attention_layernorm.view(),
                c.rms_norm_eps,
            );
        }
        proj_into(gate.view_mut(), h.view(), layer.gate_proj.view());
        proj_into(up.view_mut(), h.view(), layer.up_proj.view());
        silu_mul(gate.view_mut(), up.view());
        proj_into(tmp.view_mut(), gate.view(), layer.down_proj.view());
        x += &tmp;
    }
    cache.len = pos + t;

    // final norm + lm_head (tied to embeddings); `h` is dead after the
    // layer loop, so its last row is the norm output scratch.
    rms_norm_into(h.row_mut(t - 1), x.row(t - 1), model.norm.view(), c.rms_norm_eps);
    gemv_into(logits.view_mut(), model.embed.view(), h.row(t - 1));
    logits
}

// ---------------------------------------------------------------------------
// Sampling: argmax, or temperature + top-p (nucleus)
// ---------------------------------------------------------------------------

fn sample(logits: &Array1<f32>, temperature: f32, top_p: f32, rng: &mut impl Rng) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0 as u32;
    }
    let mut probs = temperature_probs(logits, temperature);
    // nucleus: keep the smallest prefix whose cumulative probability
    // reaches top_p, without fully sorting the whole vocabulary
    let kept_len = nucleus_len(&mut probs, top_p);
    let kept = &probs[..kept_len];
    let kept_total: f32 = kept.iter().map(|(_, p)| p).sum();
    let mut roll: f32 = rng.gen::<f32>() * kept_total;
    for &(id, p) in kept {
        roll -= p;
        if roll <= 0.0 {
            return id;
        }
    }
    kept_fallback(logits)
}

/// Temperature-scaled, normalised probabilities as `(token id, p)`
/// pairs in token-id order.
///
/// The old construction collected a separate `scaled` Vec
/// (`logit / temperature` for the whole vocabulary), folded it for
/// the max, then collected `probs` from it with
/// `exp(scaled - max)` — two vocabulary-sized allocations per
/// sampled token. Here the scaled values are collected straight
/// into the `probs` buffer, the max is folded over that buffer,
/// and the exponentiation happens in place: one allocation, each
/// logit divided exactly once, no second buffer written and
/// re-read.
///
/// How the passes are fused matters more than how many there are.
/// The maximally fused form — one scalar loop pushing scaled
/// values while tracking the max, then exponentiating in place
/// while accumulating the total — was measured first and is much
/// slower (~0.55x on the peaked bench scenario): the scalar
/// max/total dependency chains and per-element `push` stop the
/// division and `exp` loops auto-vectorising, which costs far
/// more than the extra allocation did. Recomputing
/// `v / temperature` in a second iterator map instead of
/// materialising `scaled` (max fold over logits, then collect
/// `exp(v / temperature - max)`) was faster than the old code but
/// slower than this form, which keeps every pass a separate
/// vectorisable loop and divides only once.
///
/// Every arithmetic operation is the same one, on the same values,
/// in the same order as before — `v / temperature`, the max fold
/// from `f32::NEG_INFINITY` over the scaled values in token
/// order, `exp(scaled - max)`, the left-to-right total, and
/// `p / total` — so the returned probabilities are bitwise
/// identical to the old construction, including NaN/inf logits,
/// and sampling from them picks the identical token for a given
/// RNG stream.
fn temperature_probs(logits: &Array1<f32>, temperature: f32) -> Vec<(u32, f32)> {
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i as u32, v / temperature))
        .collect();
    let max = probs.iter().map(|(_, s)| *s).fold(f32::NEG_INFINITY, f32::max);
    for p in probs.iter_mut() {
        p.1 = (p.1 - max).exp();
    }
    let total: f32 = probs.iter().map(|(_, p)| p).sum();
    for p in probs.iter_mut() {
        p.1 /= total;
    }
    probs
}

/// Reorder `probs` so its first `k` entries are the top-p nucleus in
/// descending-probability order, and return `k`.
///
/// This must produce exactly the prefix the previous implementation
/// kept: a stable sort of the full vocabulary by descending
/// probability, walked until the cumulative probability reached
/// `top_p`. A stable sort breaks probability ties by ascending token
/// id (the input order), so making that tie-break explicit in the
/// comparator turns the order into a total order (ids are unique).
/// Partial selection under a total order therefore yields the
/// identical prefix — same ids, same order — not just the same set,
/// and `cum` accumulates in the same order, so the stopping point is
/// bitwise identical too. That includes the degenerate cases: a NaN
/// `top_p` or NaN probabilities never satisfy `cum >= top_p`, so
/// everything is kept, exactly as the full-sort walk did.
///
/// Selection proceeds in chunks: `select_nth_unstable` pulls the
/// next chunk of largest remaining entries to the front of the
/// unkept suffix, only that chunk is sorted, and the cumulative walk
/// resumes. Chunk sizes adapt to a lower bound on the entries still
/// needed (see below), so a typical nucleus (tens to hundreds of
/// tokens out of ~49k) costs one linear selection plus a tiny sort
/// instead of an O(vocab log vocab) sort, while a nucleus of tens of
/// thousands still only sorts roughly the kept prefix, in pieces.
/// Once over half the vocabulary is kept, sorting the remainder
/// outright is cheaper than more selections over the suffix.
/// The same applies up front when the nucleus is provably large:
/// every kept probability is at most `p_max`, so reaching `top_p`
/// needs at least `top_p / p_max` entries; if that lower bound is
/// already a large fraction of the vocabulary, one full
/// `sort_unstable` (same total order, same prefix) beats selecting
/// chunk after chunk. This is only a strategy choice — every path
/// returns the identical prefix.
fn nucleus_len(probs: &mut [(u32, f32)], top_p: f32) -> usize {
    fn cmp(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    }
    let n = probs.len();
    let p_max = probs.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    if p_max > 0.0 && top_p / p_max > (n / 8) as f32 {
        probs.sort_unstable_by(cmp);
        let mut cum = 0.0f32;
        for i in 0..n {
            cum += probs[i].1;
            if cum >= top_p {
                return i + 1;
            }
        }
        return n;
    }
    let mut kept = 0;
    let mut cum = 0.0f32;
    let mut chunk = 256usize;
    while kept < n {
        let remaining = n - kept;
        let take = if kept > n / 2 {
            remaining
        } else {
            chunk.min(remaining)
        };
        if take < remaining {
            probs[kept..].select_nth_unstable_by(take - 1, cmp);
        }
        probs[kept..kept + take].sort_unstable_by(cmp);
        for i in kept..kept + take {
            cum += probs[i].1;
            if cum >= top_p {
                return i + 1;
            }
        }
        kept += take;
        // Size the next chunk from a lower bound on how many more
        // entries are needed: each remaining probability is at most
        // the last one kept, so reaching top_p needs at least
        // (top_p - cum) / p_last more. Clamp so a weak bound (flat
        // tail) neither stalls in tiny chunks nor sorts a huge
        // overshoot. NaN cum/p_last yields 0, clamped to the floor;
        // the walk then simply keeps everything, as before.
        let p_last = probs[kept - 1].1;
        let bound = if p_last > 0.0 {
            ((top_p - cum) / p_last).ceil() as usize
        } else {
            usize::MAX
        };
        chunk = bound.clamp(1024, 16384);
    }
    n
}

fn kept_fallback(logits: &Array1<f32>) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0 as u32
}

// ---------------------------------------------------------------------------
// CLI: tokenize → prefill → decode loop → detokenize
// ---------------------------------------------------------------------------

struct Args {
    model_dir: PathBuf,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
}

fn parse_args() -> Args {
    let mut model_dir = None;
    let mut prompt = None;
    let mut max_tokens = 200;
    let mut temperature = 0.0;
    let mut top_p = 0.9;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model_dir = Some(PathBuf::from(it.next().unwrap())),
            "--prompt" => prompt = Some(it.next().unwrap()),
            "--max-tokens" => max_tokens = it.next().unwrap().parse().unwrap(),
            "--temperature" => temperature = it.next().unwrap().parse().unwrap(),
            "--top-p" => top_p = it.next().unwrap().parse().unwrap(),
            _ => panic!("unknown argument {arg}"),
        }
    }
    Args {
        model_dir: model_dir.expect("--model <dir> is required"),
        prompt: prompt.expect("--prompt <text> is required"),
        max_tokens,
        temperature,
        top_p,
    }
}

fn main() {
    let args = parse_args();

    let t0 = Instant::now();
    let model = load_weights(&args.model_dir);
    let tokenizer = tokenizers::Tokenizer::from_file(args.model_dir.join("tokenizer.json"))
        .expect("load tokenizer.json");
    let eos = model.config.eos_token_id;
    eprintln!(
        "loaded {} params in {:?}",
        model.embed.len() + model.layers.iter().map(|l| {
            l.q_proj.len() + l.k_proj.len() + l.v_proj.len() + l.o_proj.len()
                + l.gate_proj.len() + l.up_proj.len() + l.down_proj.len()
        }).sum::<usize>(),
        t0.elapsed()
    );

    let prompt_ids = tokenizer
        .encode(args.prompt.as_str(), true)
        .unwrap()
        .get_ids()
        .to_vec();

    let max_len = prompt_ids.len() + args.max_tokens;
    let mut cache = Cache::new(&model, max_len);
    // One caller-owned workspace for prefill + every decode token:
    // forward() itself then allocates nothing per token (sample()'s
    // probs buffer is separate; see Scratch).
    let mut scratch = Scratch::new(&model, prompt_ids.len().max(1), max_len);
    let mut rng = rand::thread_rng();
    let mut generated: Vec<u32> = Vec::new();

    // prefill: one forward pass over the whole prompt
    let t0 = Instant::now();
    let mut next = sample(forward(&model, &prompt_ids, &mut cache, &mut scratch), args.temperature, args.top_p, &mut rng);
    let prefill_ms = t0.elapsed().as_millis();
    eprintln!("prefill: {} tokens in {prefill_ms} ms", prompt_ids.len());

    // decode: one token per forward pass, until EOS or max_tokens
    print!("{}", args.prompt);
    let t0 = Instant::now();
    for _ in 0..args.max_tokens {
        if next == eos {
            break;
        }
        generated.push(next);
        print!("{}", tokenizer.decode(&[next], true).unwrap());
        use std::io::Write as _;
        std::io::stdout().flush().unwrap();
        next = sample(
            forward(&model, &[next], &mut cache, &mut scratch),
            args.temperature,
            args.top_p,
            &mut rng,
        );
    }
    println!();
    eprintln!(
        "decode: {} tokens in {:?} ({:.0} tok/s)",
        generated.len(),
        t0.elapsed(),
        generated.len() as f64 / t0.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(seq: usize, heads: usize, head_dim: usize) -> Array3<f32> {
        Array3::from_shape_fn((seq, heads, head_dim), |(s, h, i)| {
            ((s * 31 + h * 7 + i) as f32).sin()
        })
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = filled(1, 3, 64);
        let orig = x.clone();
        rope(x.view_mut(), &rope_table(1, 64, 0, 10000.0));
        assert_eq!(x, orig);
    }

    #[test]
    fn rope_preserves_pair_norms() {
        let mut x = filled(4, 9, 64);
        let orig = x.clone();
        rope(x.view_mut(), &rope_table(4, 64, 17, 10000.0));
        for s in 0..4 {
            for h in 0..9 {
                for i in 0..32 {
                    let before = orig[[s, h, i]].powi(2) + orig[[s, h, i + 32]].powi(2);
                    let after = x[[s, h, i]].powi(2) + x[[s, h, i + 32]].powi(2);
                    assert!((before - after).abs() < 1e-5, "{before} vs {after}");
                }
            }
        }
    }

    #[test]
    fn greedy_sample_is_argmax() {
        let logits = Array1::from_vec(vec![0.1, 2.0, -1.0, 1.9]);
        assert_eq!(sample(&logits, 0.0, 1.0, &mut rand::thread_rng()), 1);
    }

    #[test]
    fn rope_table_matches_old_bitwise() {
        // Q and K shapes, multi-token seq, non-zero start position.
        for (seq, heads) in [(1, 9), (1, 3), (5, 9), (5, 3)] {
            let mut via_table = filled(seq, heads, 64);
            let mut via_old = via_table.clone();
            rope(via_table.view_mut(), &rope_table(seq, 64, 128, 10000.0));
            rope_old(&mut via_old, 128, 10000.0);
            assert_eq!(via_table, via_old, "seq={seq} heads={heads}");
        }
    }

    /// Old per-call trig recomputation, kept only to measure against.
    fn rope_old(x: &mut Array3<f32>, pos_start: usize, theta: f32) {
        let (seq, _, head_dim) = x.dim();
        let half = head_dim / 2;
        for s in 0..seq {
            let pos = pos_start + s;
            for i in 0..half {
                let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                for h in 0..x.dim().1 {
                    let a = x[[s, h, i]];
                    let b = x[[s, h, i + half]];
                    x[[s, h, i]] = a * cos - b * sin;
                    x[[s, h, i + half]] = a * sin + b * cos;
                }
            }
        }
    }

    fn bits(a: ArrayView1<f32>) -> Vec<u32> {
        a.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn rms_norm_into_matches_old_bitwise() {
        // Decode hidden size (576), plus odd/small lengths, zero and
        // large-magnitude inputs, NaN/inf, and strided views like (and
        // unlike) the rows forward() passes. Compare bit patterns so
        // -0.0/NaN must match too. Destination starts stale-filled.
        for len in [1, 7, 64, 576] {
            let x = Array1::from_shape_fn(len, |i| ((i * 37 % 101) as f32 - 50.0) / 7.0);
            let w = Array1::from_shape_fn(len, |i| 0.5 + (i % 13) as f32 / 11.0);
            let mut out = Array1::from_elem(len, 123.0);
            rms_norm_into(out.view_mut(), x.view(), w.view(), 1e-5);
            assert_eq!(
                bits(out.view()),
                bits(rms_norm_old(x.view(), w.view(), 1e-5).view()),
                "len={len}"
            );
            assert_eq!(
                bits(out.view()),
                bits(rms_norm_allocating(x.view(), w.view(), 1e-5).view()),
                "len={len} vs allocating"
            );
        }
        let w = Array1::from_shape_fn(576, |i| 0.5 + (i % 13) as f32 / 11.0);
        for x in [
            Array1::<f32>::zeros(576),
            Array1::from_shape_fn(576, |i| if i % 2 == 0 { 1e18 } else { -1e-18 }),
            Array1::from_shape_fn(576, |i| match i % 4 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => -0.0,
                _ => 1.5,
            }),
        ] {
            let mut out = Array1::from_elem(576, -999.0);
            rms_norm_into(out.view_mut(), x.view(), w.view(), 1e-5);
            assert_eq!(
                bits(out.view()),
                bits(rms_norm_allocating(x.view(), w.view(), 1e-5).view())
            );
        }
        // Row views into a 2-D scratch, as in forward(): x row, h row.
        let x2 = Array2::from_shape_fn((3, 576), |(r, i)| ((r * 576 + i) as f32).sin());
        let mut h = Array2::from_elem((3, 576), 42.0);
        rms_norm_into(h.row_mut(1), x2.row(1), w.view(), 1e-5);
        assert_eq!(
            bits(h.row(1)),
            bits(rms_norm_allocating(x2.row(1), w.view(), 1e-5).view())
        );
        // Fully strided views (column slices) take the fallback path.
        let xc = Array2::from_shape_fn((576, 2), |(r, c)| (r as f32 - 288.0) / 31.0 + c as f32);
        let wc = Array2::from_shape_fn((576, 2), |(r, _)| 0.5 + (r % 13) as f32 / 11.0);
        let mut oc = Array2::from_elem((576, 2), 7.0);
        rms_norm_into(
            oc.slice_mut(s![.., 1]),
            xc.slice(s![.., 0]),
            wc.slice(s![.., 0]),
            1e-5,
        );
        assert_eq!(
            bits(oc.slice(s![.., 1])),
            bits(rms_norm_allocating(xc.slice(s![.., 0]), wc.slice(s![.., 0]), 1e-5).view())
        );
    }

    #[test]
    fn rms_norm_into_allocates_nothing() {
        // One decode token at SmolLM2-135M shape: 61 calls into rows
        // of a preallocated scratch, counted with the test allocator.
        // Run single-threaded (cargo test -- --test-threads=1).
        let x = Array2::from_shape_fn((1, 576), |(_, i)| ((i * 37 % 101) as f32 - 50.0) / 7.0);
        let w = Array1::from_shape_fn(576, |i| 0.5 + (i % 13) as f32 / 11.0);
        let mut h = Array2::<f32>::zeros((1, 576));
        // Warm up, then count a full token's worth of calls.
        rms_norm_into(h.row_mut(0), x.row(0), w.view(), 1e-5);
        let before = crate::alloc_count::snapshot();
        for _ in 0..61 {
            rms_norm_into(h.row_mut(0), x.row(0), w.view(), 1e-5);
        }
        assert_eq!(crate::alloc_count::snapshot() - before, 0);
        // The allocating version it replaces: exactly one per call.
        let before = crate::alloc_count::snapshot();
        let mut acc = 0.0f32;
        for _ in 0..61 {
            acc += rms_norm_allocating(x.row(0), w.view(), 1e-5)[0];
        }
        assert_eq!(crate::alloc_count::snapshot() - before, 61);
        assert!(acc.is_finite());
    }

    /// The allocating implementation this replaced (main before this
    /// change), kept only to measure against: one fresh `Array1` per
    /// call, scaled in place, then copied into `h` by the caller.
    fn rms_norm_allocating(x: ArrayView1<f32>, w: ArrayView1<f32>, eps: f32) -> Array1<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        let mut out = x.to_owned();
        match (out.as_slice_mut(), w.as_slice()) {
            (Some(out), Some(w)) => {
                for (o, wi) in out.iter_mut().zip(w) {
                    *o *= *wi * scale;
                }
            }
            _ => {
                for (o, wi) in out.iter_mut().zip(w.iter()) {
                    *o *= *wi * scale;
                }
            }
        }
        out
    }

    /// Older two-allocation implementation, kept only to measure
    /// against: `x.to_owned()` plus `w.mapv(...)`, then a multiply.
    fn rms_norm_old(x: ArrayView1<f32>, w: ArrayView1<f32>, eps: f32) -> Array1<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        x.to_owned() * w.mapv(|v| v * scale)
    }

    /// SmolLM2-135M decode shape: hidden 576, rms_norm 2 * 30 layers
    /// + 1 final = 61 times per token. A/B: allocating (previous
    /// main, incl. the copy into `h` the caller then made) vs
    /// `rms_norm_into` a reused row, plus an alloc-vs-alloc control.
    /// Side order rotates per trial; medians reported. Synthetic,
    /// cache-hot inputs; no weights, no end-to-end claim.
    /// Run: cargo test --release rms_norm_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn rms_norm_bench() {
        const CALLS_PER_TOKEN: usize = 61;
        const ITERS: usize = 5_000;
        const TRIALS: usize = 9;
        let x = Array2::from_shape_fn((1, 576), |(_, i)| ((i * 37 % 101) as f32 - 50.0) / 7.0);
        let w = Array1::from_shape_fn(576, |i| 0.5 + (i % 13) as f32 / 11.0);
        let mut h = Array2::<f32>::zeros((1, 576));

        let run_alloc = |h: &mut Array2<f32>| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                for _ in 0..CALLS_PER_TOKEN {
                    h.row_mut(0)
                        .assign(&rms_norm_allocating(x.row(0), w.view(), 1e-5));
                    acc += h[[0, 0]] + h[[0, 575]];
                }
            }
            (t0.elapsed().as_nanos() as f64 / ITERS as f64, acc)
        };
        let run_into = |h: &mut Array2<f32>| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                for _ in 0..CALLS_PER_TOKEN {
                    rms_norm_into(h.row_mut(0), x.row(0), w.view(), 1e-5);
                    acc += h[[0, 0]] + h[[0, 575]];
                }
            }
            (t0.elapsed().as_nanos() as f64 / ITERS as f64, acc)
        };
        let _ = run_alloc(&mut h);
        let _ = run_into(&mut h);
        let (mut alloc_ns, mut into_ns, mut ctl_ns) = (Vec::new(), Vec::new(), Vec::new());
        for trial in 0..TRIALS {
            // Rotate which side runs first to cancel ordering bias.
            let (a, i, c) = match trial % 3 {
                0 => {
                    let a = run_alloc(&mut h);
                    let i = run_into(&mut h);
                    let c = run_alloc(&mut h);
                    (a, i, c)
                }
                1 => {
                    let i = run_into(&mut h);
                    let c = run_alloc(&mut h);
                    let a = run_alloc(&mut h);
                    (a, i, c)
                }
                _ => {
                    let c = run_alloc(&mut h);
                    let a = run_alloc(&mut h);
                    let i = run_into(&mut h);
                    (a, i, c)
                }
            };
            assert_eq!(a.1.to_bits(), i.1.to_bits(), "checksum mismatch");
            assert_eq!(a.1.to_bits(), c.1.to_bits(), "control checksum mismatch");
            println!(
                "trial {trial}: alloc {:.0} ns/token into {:.0} ns/token control {:.0} ns/token",
                a.0, i.0, c.0
            );
            alloc_ns.push(a.0);
            into_ns.push(i.0);
            ctl_ns.push(c.0);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (a, i, c) = (median(&mut alloc_ns), median(&mut into_ns), median(&mut ctl_ns));
        println!(
            "median ns/token (61 calls): alloc {a:.0} into {i:.0} control {c:.0};              speedup {:.3}x, control ratio {:.3}x; per call alloc {:.0} ns into {:.0} ns",
            a / i,
            a / c,
            a / CALLS_PER_TOKEN as f64,
            i / CALLS_PER_TOKEN as f64
        );
    }

    #[test]
    fn silu_mul_matches_old_bitwise() {
        // Decode shape [1, 1536], a prefill-like [5, 1536], and odd
        // shapes. Compare bit patterns, not just ==, so -0.0 and NaN
        // results must match too.
        for (rows, cols) in [(1, 1536), (5, 1536), (3, 7), (1, 1)] {
            let gate = Array2::from_shape_fn((rows, cols), |(r, i)| {
                (((r * cols + i) * 37 % 101) as f32 - 50.0) / 7.0
            });
            let up = Array2::from_shape_fn((rows, cols), |(r, i)| {
                (((r * cols + i) * 53 % 89) as f32 - 44.0) / 9.0
            });
            let expected = swiglu_old(&gate, &up);
            let mut got = gate.clone();
            silu_mul(got.view_mut(), up.view());
            assert!(
                got.iter().zip(expected.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                "shape=({rows}, {cols})"
            );
        }
        // Edge magnitudes: zeros (both signs), tiny/huge, the exp
        // overflow region, and infinities, against zero/negative up.
        let gate = Array2::from_shape_vec(
            (1, 12),
            vec![
                0.0, -0.0, 1e-18, -1e-18, 1e18, -1e18, 88.0, -88.0, 100.0, -100.0,
                f32::INFINITY, f32::NEG_INFINITY,
            ],
        )
        .unwrap();
        let up = Array2::from_shape_vec(
            (1, 12),
            vec![1.0, -1.0, 0.0, -0.0, 1e18, -1e18, 2.5, -2.5, 1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        let expected = swiglu_old(&gate, &up);
        let mut got = gate.clone();
        silu_mul(got.view_mut(), up.view());
        assert!(
            got.iter().zip(expected.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
            "edge values: {got:?} vs {expected:?}"
        );
        // Non-contiguous views (strided columns), exercising the
        // iterator fallback.
        let gate_big = Array2::from_shape_fn((2, 3072), |(r, i)| {
            (((r * 3072 + i) * 37 % 101) as f32 - 50.0) / 7.0
        });
        let up_big = Array2::from_shape_fn((2, 3072), |(r, i)| {
            (((r * 3072 + i) * 53 % 89) as f32 - 44.0) / 9.0
        });
        let expected = gate_big
            .slice(s![.., ..;2])
            .to_owned()
            .mapv(|v| v * (1.0 / (1.0 + (-v).exp())))
            * up_big.slice(s![.., ..;2]).to_owned();
        let mut gate_mut = gate_big.clone();
        silu_mul(
            gate_mut.slice_mut(s![.., ..;2]),
            up_big.slice(s![.., ..;2]),
        );
        let got = gate_mut.slice(s![.., ..;2]);
        assert!(
            got.iter().zip(expected.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
            "non-contiguous"
        );
        // Odd columns of gate_big must be untouched.
        assert_eq!(gate_mut.slice(s![.., 1..;2]), gate_big.slice(s![.., 1..;2]));
    }

    /// Old SwiGLU expression from forward(), kept only to measure
    /// against: allocates the silu buffer (`mapv`) and the product
    /// buffer (`* up`) on top of the gate buffer itself.
    fn swiglu_old(gate: &Array2<f32>, up: &Array2<f32>) -> Array2<f32> {
        gate.mapv(|v| v * (1.0 / (1.0 + (-v).exp()))) * up
    }

    /// SmolLM2-135M decode shape: intermediate 1536, t=1, 30 layers
    /// per token. The gate buffer is already owned by forward() (it
    /// is the gate_proj matmul output, discarded after use), so the
    /// new side mutates pre-made gate copies from a pool and the
    /// pool reset is untimed; the old side gets the same reset so
    /// both start with equally warm gate buffers, as in forward()
    /// where gate was just written by the matmul. Old/new order
    /// alternates per trial to cancel ordering bias under noisy load.
    /// Run: cargo test --release swiglu_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn swiglu_bench() {
        const LAYERS: usize = 30;
        const TOKENS_PER_BATCH: usize = 10;
        const BATCHES: usize = 500; // 5,000 tokens per trial
        let gate = Array2::from_shape_fn((1, 1536), |(_, i)| {
            ((i * 37 % 101) as f32 - 50.0) / 7.0
        });
        let up = Array2::from_shape_fn((1, 1536), |(_, i)| {
            ((i * 53 % 89) as f32 - 44.0) / 9.0
        });
        let mut pool: Vec<Array2<f32>> =
            (0..LAYERS * TOKENS_PER_BATCH).map(|_| gate.clone()).collect();
        let reset = |pool: &mut Vec<Array2<f32>>| {
            for buf in pool.iter_mut() {
                buf.assign(&gate);
            }
        };
        let run_old = |pool: &mut Vec<Array2<f32>>| {
            let mut acc = 0.0f32;
            let mut elapsed = std::time::Duration::ZERO;
            for _ in 0..BATCHES {
                reset(pool);
                let t0 = Instant::now();
                for buf in pool.iter() {
                    let y = swiglu_old(buf, &up);
                    acc += y[[0, 0]] + y[[0, 1535]];
                }
                elapsed += t0.elapsed();
            }
            (elapsed, acc)
        };
        let run_new = |pool: &mut Vec<Array2<f32>>| {
            let mut acc = 0.0f32;
            let mut elapsed = std::time::Duration::ZERO;
            for _ in 0..BATCHES {
                reset(pool);
                let t0 = Instant::now();
                for buf in pool.iter_mut() {
                    silu_mul(buf.view_mut(), up.view());
                    acc += buf[[0, 0]] + buf[[0, 1535]];
                }
                elapsed += t0.elapsed();
            }
            (elapsed, acc)
        };
        // Warm up allocator/code paths for both.
        let _ = run_old(&mut pool);
        let _ = run_new(&mut pool);
        let tokens = (TOKENS_PER_BATCH * BATCHES) as f64;
        for trial in 0..7 {
            let (old, new) = if trial % 2 == 0 {
                let o = run_old(&mut pool);
                let n = run_new(&mut pool);
                (o, n)
            } else {
                let n = run_new(&mut pool);
                let o = run_old(&mut pool);
                (o, n)
            };
            assert_eq!(old.1.to_bits(), new.1.to_bits(), "checksum mismatch");
            println!(
                "trial {trial}: old {:?} ({:.0} ns/token, {:.0} ns/call) new {:?} ({:.0} ns/token, {:.0} ns/call) speedup {:.3}x checksum {}",
                old.0,
                old.0.as_nanos() as f64 / tokens,
                old.0.as_nanos() as f64 / (tokens * LAYERS as f64),
                new.0,
                new.0.as_nanos() as f64 / tokens,
                new.0.as_nanos() as f64 / (tokens * LAYERS as f64),
                old.0.as_secs_f64() / new.0.as_secs_f64(),
                old.1
            );
        }
    }

    /// SmolLM2-135M decode shape: 30 layers, Q [1,9,64], K [1,3,64].
    /// Run: cargo test --release rope_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn rope_bench() {
        const LAYERS: usize = 30;
        const ITERS: usize = 20_000;
        for trial in 0..5 {
            let mut q = filled(1, 9, 64);
            let mut k = filled(1, 3, 64);
            let t0 = Instant::now();
            for it in 0..ITERS {
                for _ in 0..LAYERS {
                    rope_old(&mut q, 128 + it % 8, 10000.0);
                    rope_old(&mut k, 128 + it % 8, 10000.0);
                }
            }
            let old = t0.elapsed();
            let t0 = Instant::now();
            for it in 0..ITERS {
                let table = rope_table(1, 64, 128 + it % 8, 10000.0);
                for _ in 0..LAYERS {
                    rope(q.view_mut(), &table);
                    rope(k.view_mut(), &table);
                }
            }
            let new = t0.elapsed();
            println!(
                "trial {trial}: old {:?} ({:.0} ns/token) new {:?} ({:.0} ns/token) speedup {:.2}x checksum {}",
                old,
                old.as_nanos() as f64 / ITERS as f64,
                new,
                new.as_nanos() as f64 / ITERS as f64,
                old.as_secs_f64() / new.as_secs_f64(),
                q[[0, 0, 0]] + k[[0, 0, 0]]
            );
        }
    }

    /// Old per-head implementation, kept only to measure against:
    /// fresh `scores` Vec, `exps` collected into a second Vec, and a
    /// zeroed `out` Array1 per head.
    fn attend_head_old(
        q_h: ArrayView1<f32>,
        k: ArrayView2<f32>,
        v: ArrayView2<f32>,
        upto: usize,
        scale: f32,
    ) -> Array1<f32> {
        let head_dim = q_h.len();
        let mut scores = Vec::with_capacity(upto);
        for j in 0..upto {
            scores.push(dot(q_h, k.row(j)) * scale);
        }
        let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut out = Array1::<f32>::zeros(head_dim);
        for (j, e) in exps.iter().enumerate() {
            let a = e / sum;
            let v_j = v.row(j);
            for d_i in 0..head_dim {
                out[d_i] += a * v_j[d_i];
            }
        }
        out
    }

    #[test]
    fn attend_head_matches_old_bitwise() {
        // Decode head_dim 64 at several KV lengths (incl. upto < rows,
        // as mid-prefill), an odd head_dim, uniform scores (zero q),
        // and scores large enough that most exps underflow to 0.
        // Compare bit patterns so -0.0/NaN must match too. The scratch
        // Vec and out slice start full of junk and are reused across
        // calls with shrinking `upto`, to prove no stale state leaks.
        let mut scratch: Vec<f32> = vec![123.0; 512];
        for (head_dim, rows, upto, q_scale) in [
            (64, 128, 1, 1.0f32),
            (64, 128, 128, 1.0),
            (64, 128, 37, 1.0),
            (64, 16, 16, 0.0),
            (64, 64, 64, 100.0),
            (7, 9, 9, 1.0),
            (1, 3, 2, 1.0),
        ] {
            let q = Array1::from_shape_fn(head_dim, |i| {
                (((i * 37 % 101) as f32 - 50.0) / 7.0) * q_scale
            });
            let k = Array2::from_shape_fn((rows, head_dim), |(r, i)| {
                (((r * head_dim + i) * 53 % 89) as f32 - 44.0) / 9.0
            });
            let v = Array2::from_shape_fn((rows, head_dim), |(r, i)| {
                (((r * head_dim + i) * 29 % 83) as f32 - 41.0) / 11.0
            });
            let scale = 1.0 / (head_dim as f32).sqrt();
            let expected = attend_head_old(q.view(), k.view(), v.view(), upto, scale);
            let mut out = vec![-999.0f32; head_dim];
            attend_head(q.view(), k.view(), v.view(), upto, scale, &mut scratch, &mut out);
            assert!(
                out.iter().zip(expected.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
                "head_dim={head_dim} rows={rows} upto={upto} q_scale={q_scale}"
            );
        }
    }

    /// SmolLM2-135M decode shape: 9 heads x 30 layers = 270 head
    /// calls per token, head_dim 64, 3 KV heads. K/V buffers are
    /// distinct per (layer, kv head) so the working set resembles a
    /// real decode step rather than one cache-hot buffer. Three
    /// sides per trial — old, new, and old again as an
    /// identical-code control for the noise floor — with the order
    /// rotated per trial. Run:
    /// cargo test --release attend_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn attend_bench() {
        const LAYERS: usize = 30;
        const HEADS: usize = 9;
        const KV_HEADS: usize = 3;
        const HEAD_DIM: usize = 64;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for (kv_len, tokens) in [(16usize, 400usize), (128, 100), (512, 25)] {
            let qs: Vec<Array1<f32>> = (0..HEADS)
                .map(|h| {
                    Array1::from_shape_fn(HEAD_DIM, |i| {
                        (((h * HEAD_DIM + i) * 37 % 101) as f32 - 50.0) / 7.0
                    })
                })
                .collect();
            let cache: Vec<(Array2<f32>, Array2<f32>)> = (0..LAYERS * KV_HEADS)
                .map(|n| {
                    let mk = |seed: usize| {
                        Array2::from_shape_fn((kv_len, HEAD_DIM), |(r, i)| {
                            (((n * kv_len * HEAD_DIM + r * HEAD_DIM + i) * seed % 89) as f32
                                - 44.0)
                                / 9.0
                        })
                    };
                    (mk(53), mk(29))
                })
                .collect();
            let run_old = |cache: &Vec<(Array2<f32>, Array2<f32>)>| {
                let mut acc = 0.0f32;
                let t0 = Instant::now();
                for _ in 0..tokens {
                    for li in 0..LAYERS {
                        for hh in 0..HEADS {
                            let (k, v) = &cache[li * KV_HEADS + hh / (HEADS / KV_HEADS)];
                            let out = attend_head_old(qs[hh].view(), k.view(), v.view(), kv_len, scale);
                            acc += out[0] + out[HEAD_DIM - 1];
                        }
                    }
                }
                (t0.elapsed(), acc)
            };
            let run_new = |cache: &Vec<(Array2<f32>, Array2<f32>)>| {
                let mut acc = 0.0f32;
                let mut scratch: Vec<f32> = Vec::new();
                let mut out = vec![0.0f32; HEAD_DIM];
                let t0 = Instant::now();
                for _ in 0..tokens {
                    for li in 0..LAYERS {
                        for hh in 0..HEADS {
                            let (k, v) = &cache[li * KV_HEADS + hh / (HEADS / KV_HEADS)];
                            attend_head(
                                qs[hh].view(),
                                k.view(),
                                v.view(),
                                kv_len,
                                scale,
                                &mut scratch,
                                &mut out,
                            );
                            acc += out[0] + out[HEAD_DIM - 1];
                        }
                    }
                }
                (t0.elapsed(), acc)
            };
            // Warm up allocator/code paths for both.
            let _ = run_old(&cache);
            let _ = run_new(&cache);
            for trial in 0..5 {
                // Rotate which side runs first/middle/last.
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["old", "new", "ctl"],
                    1 => ["new", "ctl", "old"],
                    _ => ["ctl", "old", "new"],
                };
                let mut res: [Option<(std::time::Duration, f32)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "new" { run_new(&cache) } else { run_old(&cache) };
                    res[match side { "old" => 0, "new" => 1, _ => 2 }] = Some(r);
                }
                let (old, new, ctl) = (res[0].unwrap(), res[1].unwrap(), res[2].unwrap());
                assert_eq!(old.1.to_bits(), new.1.to_bits(), "checksum mismatch");
                assert_eq!(old.1.to_bits(), ctl.1.to_bits(), "control checksum mismatch");
                let per_token = |d: std::time::Duration| d.as_nanos() as f64 / tokens as f64;
                println!(
                    "kv={kv_len} trial {trial}: old {:.0} ns/token new {:.0} ns/token speedup {:.3}x control(old/old) {:.3}x checksum {}",
                    per_token(old.0),
                    per_token(new.0),
                    old.0.as_secs_f64() / new.0.as_secs_f64(),
                    old.0.as_secs_f64() / ctl.0.as_secs_f64(),
                    old.1
                );
            }
        }
    }

    /// Old sequential dot, kept only as the error reference and
    /// bench baseline for the lane-accumulator `dot`.
    fn dot_old(a: ArrayView1<f32>, b: ArrayView1<f32>) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn dot_within_summation_error_bound() {
        // The lane order is not bitwise identical to the sequential
        // sum; assert instead that both stay within the standard
        // summation bound O(n * eps * sum|x_i*y_i|) of the f64
        // reference, and of each other. Lengths cover empty, below /
        // at / above the 8-lane chunk, head_dim 64, and hidden 576.
        for len in [0, 1, 7, 8, 9, 63, 64, 65, 576] {
            let a = Array1::from_shape_fn(len, |i| (((i * 37 % 101) as f32) - 50.0) / 7.0);
            let b = Array1::from_shape_fn(len, |i| (((i * 53 % 89) as f32) - 44.0) / 9.0);
            let exact: f64 = a.iter().zip(b.iter()).map(|(x, y)| *x as f64 * *y as f64).sum();
            let sum_abs: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (*x as f64 * *y as f64).abs())
                .sum();
            let bound = 2.0 * len as f64 * f32::EPSILON as f64 * sum_abs + 1e-30;
            let new = dot(a.view(), b.view()) as f64;
            let old = dot_old(a.view(), b.view()) as f64;
            assert!((new - exact).abs() <= bound, "len={len} new={new} exact={exact}");
            assert!((old - exact).abs() <= bound, "len={len} old={old} exact={exact}");
            assert!((new - old).abs() <= 2.0 * bound, "len={len} new={new} old={old}");
        }
        // Cancellation-heavy: large terms nearly cancelling, where
        // reassociation error is largest relative to the result.
        let a = Array1::from_shape_fn(64, |i| if i % 2 == 0 { 1e6 } else { -1e6 + i as f32 });
        let b = Array1::from_shape_fn(64, |i| 1.0 + (i % 5) as f32 / 3.0);
        let exact: f64 = a.iter().zip(b.iter()).map(|(x, y)| *x as f64 * *y as f64).sum();
        let sum_abs: f64 = a.iter().zip(b.iter()).map(|(x, y)| (*x as f64 * *y as f64).abs()).sum();
        let bound = 2.0 * 64.0 * f32::EPSILON as f64 * sum_abs;
        assert!((dot(a.view(), b.view()) as f64 - exact).abs() <= bound);
        // Non-contiguous views take the sequential fallback and are
        // bitwise identical to the old implementation.
        let a2 = Array2::from_shape_fn((128, 2), |(r, _)| ((r * 37 % 101) as f32 - 50.0) / 7.0);
        let b2 = Array2::from_shape_fn((128, 2), |(r, _)| ((r * 53 % 89) as f32 - 44.0) / 9.0);
        assert_eq!(
            dot(a2.column(0), b2.column(0)).to_bits(),
            dot_old(a2.column(0), b2.column(0)).to_bits()
        );
        // Length mismatch truncates to the shorter input, as zip did.
        let short = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let long = Array1::from_vec(vec![4.0, 5.0, 6.0, 100.0]);
        assert_eq!(dot(short.view(), long.view()), 32.0);
        // NaN propagates.
        let nan = Array1::from_vec(vec![1.0, f32::NAN]);
        assert!(dot(nan.view(), short.slice(s![..2])).is_nan());
    }

    /// Attention-score shape: head_dim 64, K buffers distinct per
    /// (layer, kv head) = 30 x 3, q per query head shared across
    /// layers as an approximation of the decode working set. Three
    /// sides per trial — old, new, old again as identical-code
    /// control — order rotated per trial. Checksums differ in the
    /// last bits (reassociation), so they are compared within a
    /// relative tolerance, not bitwise. Run:
    /// cargo test --release dot_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn dot_bench() {
        const LAYERS: usize = 30;
        const HEADS: usize = 9;
        const KV_HEADS: usize = 3;
        const HEAD_DIM: usize = 64;
        let qs: Vec<Array1<f32>> = (0..HEADS)
            .map(|h| {
                Array1::from_shape_fn(HEAD_DIM, |i| {
                    (((h * HEAD_DIM + i) * 37 % 101) as f32 - 50.0) / 7.0
                })
            })
            .collect();
        for (kv_len, tokens) in [(16usize, 200usize), (128, 25), (512, 6)] {
            let cache: Vec<Array2<f32>> = (0..LAYERS * KV_HEADS)
                .map(|n| {
                    Array2::from_shape_fn((kv_len, HEAD_DIM), |(r, i)| {
                        (((n * kv_len * HEAD_DIM + r * HEAD_DIM + i) * 53 % 89) as f32 - 44.0)
                            / 9.0
                    })
                })
                .collect();
            let run = |f: fn(ArrayView1<f32>, ArrayView1<f32>) -> f32| {
                let mut acc = 0.0f32;
                let t0 = Instant::now();
                for _ in 0..tokens {
                    for li in 0..LAYERS {
                        for hh in 0..HEADS {
                            let k = &cache[li * KV_HEADS + hh / (HEADS / KV_HEADS)];
                            for j in 0..kv_len {
                                acc += f(qs[hh].view(), k.row(j));
                            }
                        }
                    }
                }
                (t0.elapsed(), acc)
            };
            let _ = run(dot_old);
            let _ = run(dot);
            let dots = (tokens * LAYERS * HEADS * kv_len) as f64;
            for trial in 0..7 {
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["old", "new", "ctl"],
                    1 => ["new", "ctl", "old"],
                    _ => ["ctl", "old", "new"],
                };
                let mut res: [Option<(std::time::Duration, f32)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "new" { run(dot) } else { run(dot_old) };
                    res[match side { "old" => 0, "new" => 1, _ => 2 }] = Some(r);
                }
                let (old, new, ctl) = (res[0].unwrap(), res[1].unwrap(), res[2].unwrap());
                assert_eq!(old.1.to_bits(), ctl.1.to_bits(), "control checksum mismatch");
                let rel = ((new.1 - old.1) / old.1).abs();
                assert!(rel < 1e-4, "checksum rel diff {rel}");
                println!(
                    "kv={kv_len} trial {trial}: old {:.1} ns/dot new {:.1} ns/dot speedup {:.2}x control(old/old) {:.2}x checksum_rel_diff {:.2e}",
                    old.0.as_nanos() as f64 / dots,
                    new.0.as_nanos() as f64 / dots,
                    old.0.as_secs_f64() / new.0.as_secs_f64(),
                    old.0.as_secs_f64() / ctl.0.as_secs_f64(),
                    rel
                );
            }
        }
    }

    /// Sampling as of main aa36c70 (partial-select nucleus, separate
    /// `scaled` Vec), kept only as the equivalence reference and
    /// bench baseline for the fused `temperature_probs`.
    fn sample_prev(logits: &Array1<f32>, temperature: f32, top_p: f32, rng: &mut impl Rng) -> u32 {
        if temperature <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0 as u32;
        }
        let scaled: Vec<f32> = logits.iter().map(|v| v / temperature).collect();
        let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> = scaled
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, (v - max).exp()))
            .collect();
        let total: f32 = probs.iter().map(|(_, p)| p).sum();
        for p in probs.iter_mut() {
            p.1 /= total;
        }
        let kept_len = nucleus_len(&mut probs, top_p);
        let kept = &probs[..kept_len];
        let kept_total: f32 = kept.iter().map(|(_, p)| p).sum();
        let mut roll: f32 = rng.gen::<f32>() * kept_total;
        for &(id, p) in kept {
            roll -= p;
            if roll <= 0.0 {
                return id;
            }
        }
        kept_fallback(logits)
    }

    /// Old full-sort sampling, kept only as the equivalence reference
    /// and bench baseline for `nucleus_len`.
    fn sample_old(logits: &Array1<f32>, temperature: f32, top_p: f32, rng: &mut impl Rng) -> u32 {
        if temperature <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0 as u32;
        }
        let scaled: Vec<f32> = logits.iter().map(|v| v / temperature).collect();
        let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> = scaled
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, (v - max).exp()))
            .collect();
        let total: f32 = probs.iter().map(|(_, p)| p).sum();
        for p in probs.iter_mut() {
            p.1 /= total;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut kept: Vec<(u32, f32)> = Vec::new();
        let mut cum = 0.0;
        for p in probs {
            kept.push(p);
            cum += p.1;
            if cum >= top_p {
                break;
            }
        }
        let kept_total: f32 = kept.iter().map(|(_, p)| p).sum();
        let mut roll: f32 = rng.gen::<f32>() * kept_total;
        for (id, p) in kept {
            roll -= p;
            if roll <= 0.0 {
                return id;
            }
        }
        kept_fallback(logits)
    }

    fn probs_of(logits: &Array1<f32>, temperature: f32) -> Vec<(u32, f32)> {
        let scaled: Vec<f32> = logits.iter().map(|v| v / temperature).collect();
        let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> = scaled
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, (v - max).exp()))
            .collect();
        let total: f32 = probs.iter().map(|(_, p)| p).sum();
        for p in probs.iter_mut() {
            p.1 /= total;
        }
        probs
    }

    fn nucleus_old(probs: &[(u32, f32)], top_p: f32) -> Vec<(u32, f32)> {
        let mut sorted = probs.to_vec();
        // Stable sort, as the old code did: ties keep ascending id.
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut kept = Vec::new();
        let mut cum = 0.0;
        for p in sorted {
            kept.push(p);
            cum += p.1;
            if cum >= top_p {
                break;
            }
        }
        kept
    }

    /// Deterministic xorshift64* in [0, 1) for test data.
    fn test_rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed | 1;
        move || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let x = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (x >> 40) as f32 / (1u32 << 24) as f32
        }
    }

    fn logits_case(kind: &str, n: usize, seed: u64) -> Array1<f32> {
        let mut rnd = test_rng(seed);
        Array1::from_shape_fn(n, |i| match kind {
            // Sum of uniforms: roughly normal, sd ~1.15.
            "normal" => (rnd() + rnd() + rnd() + rnd() - 2.0) * 2.0,
            "flat" => (rnd() - 0.5) * 0.02,
            // Only 5 distinct values: ties everywhere, including at
            // the nucleus boundary.
            "quantized" => ((rnd() * 5.0) as i32 - 2) as f32,
            "uniform" => 1.25,
            "peaked" => {
                if i == n / 3 {
                    20.0
                } else {
                    -5.0 + rnd()
                }
            }
            "two-max" => {
                if i == 1 || i + 2 == n {
                    3.0
                } else {
                    rnd() - 2.0
                }
            }
            _ => unreachable!(),
        })
    }

    #[test]
    fn sample_matches_old_exactly() {
        use rand::SeedableRng;
        let mut cases: Vec<(String, Array1<f32>)> = Vec::new();
        for n in [1usize, 2, 3, 17, 63, 64, 65, 100, 1000] {
            for kind in ["normal", "flat", "quantized", "uniform", "peaked", "two-max"] {
                cases.push((
                    format!("{kind}/n={n}"),
                    logits_case(kind, n, 0x1234 + n as u64),
                ));
            }
        }
        for kind in ["normal", "flat", "quantized", "uniform"] {
            cases.push((format!("{kind}/n=49152"), logits_case(kind, 49152, 99)));
        }
        cases.push((
            "nan-mixed".into(),
            Array1::from_vec(vec![f32::NAN, 1.0, f32::NAN, 2.0, f32::NEG_INFINITY, 0.5]),
        ));
        cases.push(("all-nan".into(), Array1::from_vec(vec![f32::NAN; 7])));
        cases.push((
            "inf".into(),
            Array1::from_vec(vec![1.0, f32::INFINITY, 2.0, f32::INFINITY]),
        ));
        cases.push((
            "neg-inf-mixed".into(),
            Array1::from_vec(vec![f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, -1.0]),
        ));

        for (name, logits) in &cases {
            for temperature in [0.05f32, 0.8, 1.0, 2.0, 100.0] {
                let probs = probs_of(logits, temperature);
                // Fused construction must be bitwise identical to
                // the separate-`scaled`-Vec one (`probs_of`).
                let fused = temperature_probs(logits, temperature);
                assert_eq!(fused.len(), probs.len(), "{name} temp={temperature}");
                assert!(
                    fused
                        .iter()
                        .zip(&probs)
                        .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()),
                    "{name} temp={temperature}: fused probs differ bitwise"
                );
                for top_p in [-1.0f32, 0.0, 0.5, 0.9, 0.99, 1.0, 1.5, f32::NAN] {
                    // Nucleus prefix must match bitwise: same ids in
                    // the same order, same probability bit patterns.
                    let expected = nucleus_old(&probs, top_p);
                    let mut got = probs.clone();
                    let k = nucleus_len(&mut got, top_p);
                    assert_eq!(
                        k,
                        expected.len(),
                        "{name} temp={temperature} top_p={top_p}"
                    );
                    assert!(
                        got[..k]
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()),
                        "{name} temp={temperature} top_p={top_p}: prefix differs"
                    );
                    // And the chosen token must match for identical
                    // RNG streams.
                    let draws = if logits.len() > 10_000 { 2 } else { 50 };
                    let mut rng_new = rand::rngs::StdRng::seed_from_u64(42);
                    let mut rng_old = rand::rngs::StdRng::seed_from_u64(42);
                    let mut rng_prev = rand::rngs::StdRng::seed_from_u64(42);
                    for draw in 0..draws {
                        let got = sample(logits, temperature, top_p, &mut rng_new);
                        assert_eq!(
                            got,
                            sample_old(logits, temperature, top_p, &mut rng_old),
                            "{name} temp={temperature} top_p={top_p} draw={draw}"
                        );
                        assert_eq!(
                            got,
                            sample_prev(logits, temperature, top_p, &mut rng_prev),
                            "{name} temp={temperature} top_p={top_p} draw={draw} (prev)"
                        );
                    }
                }
            }
        }
    }

    /// SmolLM2-135M vocab (49152), temperature 0.8, top_p 0.9, over
    /// synthetic logit distributions from peaked to uniform (the
    /// uniform case is the worst case for partial selection: the
    /// nucleus is 90% of the vocab). Whole `sample()` is timed, so
    /// the exp/normalise pass and allocations both sides share are
    /// included; only the sort-vs-select difference varies. Three
    /// sides per trial — old, new, old again as identical-code
    /// control — order rotated per trial, identical RNG seeds, token
    /// checksum asserted equal. Same logits every rep (cache-hot;
    /// real decode logits are fresh each token, equally for both).
    /// Run: cargo test --release sample_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn sample_bench() {
        use rand::SeedableRng;
        const VOCAB: usize = 49152;
        const REPS: usize = 100;
        let scenarios: Vec<(&str, Array1<f32>)> = vec![
            ("normal-x6", logits_case("normal", VOCAB, 7) * 6.0),
            ("normal-x3", logits_case("normal", VOCAB, 7) * 3.0),
            ("normal-x1", logits_case("normal", VOCAB, 7)),
            ("normal-x0.25", logits_case("normal", VOCAB, 7) * 0.25),
            ("uniform", logits_case("uniform", VOCAB, 7)),
        ];
        for (name, logits) in &scenarios {
            let probs = probs_of(logits, 0.8);
            let kept = nucleus_old(&probs, 0.9).len();
            let p_max = probs.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
            println!("{name}: nucleus size {kept} of {VOCAB}, p_max {p_max:.6}, k lower bound {:.0}", 0.9 / p_max);
            let run = |f: fn(&Array1<f32>, f32, f32, &mut rand::rngs::StdRng) -> u32| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(1234);
                let mut acc = 0u64;
                let t0 = Instant::now();
                for _ in 0..REPS {
                    acc += f(logits, 0.8, 0.9, &mut rng) as u64;
                }
                (t0.elapsed(), acc)
            };
            let _ = run(sample_old);
            let _ = run(sample);
            for trial in 0..5 {
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["old", "new", "ctl"],
                    1 => ["new", "ctl", "old"],
                    _ => ["ctl", "old", "new"],
                };
                let mut res: [Option<(std::time::Duration, u64)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "new" { run(sample) } else { run(sample_old) };
                    res[match side {
                        "old" => 0,
                        "new" => 1,
                        _ => 2,
                    }] = Some(r);
                }
                let (old, new, ctl) = (res[0].unwrap(), res[1].unwrap(), res[2].unwrap());
                assert_eq!(old.1, new.1, "token checksum mismatch");
                assert_eq!(old.1, ctl.1, "control checksum mismatch");
                let per = |d: std::time::Duration| d.as_secs_f64() * 1e6 / REPS as f64;
                println!(
                    "{name} trial {trial}: old {:.0} us/sample new {:.0} us/sample speedup {:.3}x control(old/old) {:.3}x",
                    per(old.0),
                    per(new.0),
                    old.0.as_secs_f64() / new.0.as_secs_f64(),
                    old.0.as_secs_f64() / ctl.0.as_secs_f64()
                );
            }
        }
    }

    /// Whole-`sample()` A/B for the fused `temperature_probs`:
    /// previous main implementation (`sample_prev`, separate
    /// `scaled` Vec) vs current `sample`, plus `sample_prev` again
    /// as identical-code control. Same scenarios/methodology as
    /// `sample_bench` (vocab 49152, temp 0.8, top_p 0.9, synthetic
    /// distributions, same logits every rep so cache-hot, identical
    /// RNG seeds, token checksum asserted, side order rotated per
    /// trial); more reps/trials because the expected delta is a
    /// smaller fraction of the whole than the nucleus change was.
    /// Run: cargo test --release sample_fused_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn sample_fused_bench() {
        use rand::SeedableRng;
        const VOCAB: usize = 49152;
        const REPS: usize = 200;
        const TRIALS: usize = 7;
        let scenarios: Vec<(&str, Array1<f32>)> = vec![
            ("normal-x6", logits_case("normal", VOCAB, 7) * 6.0),
            ("normal-x3", logits_case("normal", VOCAB, 7) * 3.0),
            ("normal-x1", logits_case("normal", VOCAB, 7)),
            ("normal-x0.25", logits_case("normal", VOCAB, 7) * 0.25),
            ("uniform", logits_case("uniform", VOCAB, 7)),
        ];
        for (name, logits) in &scenarios {
            let kept = nucleus_old(&probs_of(logits, 0.8), 0.9).len();
            println!("{name}: nucleus size {kept} of {VOCAB}");
            let run = |f: fn(&Array1<f32>, f32, f32, &mut rand::rngs::StdRng) -> u32| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(1234);
                let mut acc = 0u64;
                let t0 = Instant::now();
                for _ in 0..REPS {
                    acc += f(logits, 0.8, 0.9, &mut rng) as u64;
                }
                (t0.elapsed(), acc)
            };
            let _ = run(sample_prev);
            let _ = run(sample);
            let mut speedups = Vec::new();
            let mut controls = Vec::new();
            let mut prev_us = Vec::new();
            let mut new_us = Vec::new();
            for trial in 0..TRIALS {
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["prev", "new", "ctl"],
                    1 => ["new", "ctl", "prev"],
                    _ => ["ctl", "prev", "new"],
                };
                let mut res: [Option<(std::time::Duration, u64)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "new" { run(sample) } else { run(sample_prev) };
                    res[match side {
                        "prev" => 0,
                        "new" => 1,
                        _ => 2,
                    }] = Some(r);
                }
                let (prev, new, ctl) = (res[0].unwrap(), res[1].unwrap(), res[2].unwrap());
                assert_eq!(prev.1, new.1, "token checksum mismatch");
                assert_eq!(prev.1, ctl.1, "control checksum mismatch");
                let per = |d: std::time::Duration| d.as_secs_f64() * 1e6 / REPS as f64;
                let speedup = prev.0.as_secs_f64() / new.0.as_secs_f64();
                let control = prev.0.as_secs_f64() / ctl.0.as_secs_f64();
                speedups.push(speedup);
                controls.push(control);
                prev_us.push(per(prev.0));
                new_us.push(per(new.0));
                println!(
                    "{name} trial {trial}: prev {:.0} us/sample new {:.0} us/sample speedup {:.3}x control(prev/prev) {:.3}x",
                    per(prev.0),
                    per(new.0),
                    speedup,
                    control
                );
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            println!(
                "{name} MEDIAN: prev {:.0} us/sample new {:.0} us/sample speedup {:.3}x control {:.3}x",
                median(&mut prev_us),
                median(&mut new_us),
                median(&mut speedups),
                median(&mut controls)
            );
        }
    }

    /// Deterministic synthetic model for forward-level tests; weights
    /// are small patterned values, no files needed.
    fn synthetic_model(
        layers: usize,
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        intermediate: usize,
        vocab: usize,
    ) -> Model {
        let mat = |rows: usize, cols: usize, seed: usize| {
            Array2::from_shape_fn((rows, cols), |(r, c)| {
                (((r * cols + c + seed * 131) * 37 % 89) as f32 - 44.0) / 977.0
            })
        };
        let vec = |len: usize, seed: usize| {
            Array1::from_shape_fn(len, |i| 0.75 + ((i + seed * 17) % 13) as f32 / 29.0)
        };
        let head_dim = hidden / heads;
        Model {
            config: Config {
                hidden_size: hidden,
                intermediate_size: intermediate,
                num_hidden_layers: layers,
                num_attention_heads: heads,
                num_key_value_heads: kv_heads,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                eos_token_id: 0,
                tie_word_embeddings: true,
            },
            embed: mat(vocab, hidden, 1),
            layers: (0..layers)
                .map(|l| Layer {
                    input_layernorm: vec(hidden, l),
                    q_proj: mat(heads * head_dim, hidden, 10 + l),
                    k_proj: mat(kv_heads * head_dim, hidden, 40 + l),
                    v_proj: mat(kv_heads * head_dim, hidden, 70 + l),
                    o_proj: mat(hidden, hidden, 100 + l),
                    post_attention_layernorm: vec(hidden, 130 + l),
                    gate_proj: mat(intermediate, hidden, 160 + l),
                    up_proj: mat(intermediate, hidden, 190 + l),
                    down_proj: mat(hidden, intermediate, 220 + l),
                })
                .collect(),
            norm: vec(hidden, 250),
        }
    }

    /// The allocating forward this replaced (main before this change),
    /// kept only to measure against: every matmul output is a fresh
    /// buffer, 7 allocations per layer.
    fn forward_allocating(model: &Model, tokens: &[u32], cache: &mut Cache) -> Array1<f32> {
        let c = &model.config;
        let t = tokens.len();
        let d = c.hidden_size;
        let n_heads = c.num_attention_heads;
        let n_kv = c.num_key_value_heads;
        let head_dim = d / n_heads;
        let pos = cache.len;
        let rope_table = rope_table(t, head_dim, pos, c.rope_theta);
        let mut x = Array2::<f32>::zeros((t, d));
        for (i, &tok) in tokens.iter().enumerate() {
            x.row_mut(i).assign(&model.embed.row(tok as usize));
        }
        let mut h = Array2::<f32>::zeros((t, d));
        let mut attn = Array2::<f32>::zeros((t, d));
        let mut scores: Vec<f32> = Vec::new();
        for (li, layer) in model.layers.iter().enumerate() {
            for i in 0..t {
                rms_norm_into(h.row_mut(i), x.row(i), layer.input_layernorm.view(), c.rms_norm_eps);
            }
            let mut q = h.dot(&layer.q_proj.t()).into_shape_with_order((t, n_heads, head_dim)).unwrap();
            let mut k = h.dot(&layer.k_proj.t()).into_shape_with_order((t, n_kv, head_dim)).unwrap();
            let v = h.dot(&layer.v_proj.t()).into_shape_with_order((t, n_kv, head_dim)).unwrap();
            rope(q.view_mut(), &rope_table);
            rope(k.view_mut(), &rope_table);
            for hh in 0..n_kv {
                for s in 0..t {
                    cache.k[li].slice_mut(s![hh, pos + s, ..]).assign(&k.slice(s![s, hh, ..]));
                    cache.v[li].slice_mut(s![hh, pos + s, ..]).assign(&v.slice(s![s, hh, ..]));
                }
            }
            attn.fill(0.0);
            let group = n_heads / n_kv;
            let scale = 1.0 / (head_dim as f32).sqrt();
            for s in 0..t {
                let upto = pos + s + 1;
                for hh in 0..n_heads {
                    let kvh = hh / group;
                    let mut row = attn.row_mut(s);
                    let row = row.as_slice_mut().expect("attn row is contiguous");
                    attend_head(
                        q.slice(s![s, hh, ..]),
                        cache.k[li].slice(s![kvh, .., ..]),
                        cache.v[li].slice(s![kvh, .., ..]),
                        upto,
                        scale,
                        &mut scores,
                        &mut row[hh * head_dim..(hh + 1) * head_dim],
                    );
                }
            }
            x += &attn.dot(&layer.o_proj.t());
            for i in 0..t {
                rms_norm_into(h.row_mut(i), x.row(i), layer.post_attention_layernorm.view(), c.rms_norm_eps);
            }
            let mut gate = h.dot(&layer.gate_proj.t());
            let up = h.dot(&layer.up_proj.t());
            silu_mul(gate.view_mut(), up.view());
            let mlp = gate.dot(&layer.down_proj.t());
            x += &mlp;
        }
        cache.len = pos + t;
        rms_norm_into(h.row_mut(t - 1), x.row(t - 1), model.norm.view(), c.rms_norm_eps);
        h.row(t - 1).dot(&model.embed.t())
    }

    #[test]
    fn matmul_into_matches_dot_bitwise() {
        // Decode (t=1) and prefill (t=5) shapes, weight passed as a
        // transposed view exactly as forward passes proj.t(), and
        // scratch pre-filled with NaN: beta=0 must overwrite, never
        // accumulate stale values into the result.
        for (t, din, dout) in [(1, 576, 576), (1, 576, 192), (1, 576, 1536), (5, 64, 128), (3, 7, 5)] {
            let a = Array2::from_shape_fn((t, din), |(r, c)| {
                (((r * din + c) * 37 % 101) as f32 - 50.0) / 61.0
            });
            let w = Array2::from_shape_fn((dout, din), |(r, c)| {
                (((r * din + c) * 53 % 89) as f32 - 44.0) / 977.0
            });
            let expected = a.dot(&w.t());
            let mut out = Array2::from_elem((t, dout), f32::NAN);
            matmul_into(out.view_mut(), a.view(), w.t());
            assert!(
                out.iter().zip(expected.iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                "shape t={t} din={din} dout={dout}"
            );
        }
    }

    #[test]
    fn forward_gemv_decode_within_error_of_old() {
        // Prefill then several decode steps on a synthetic model,
        // against the allocating gemm forward. Prefill projections
        // are still gemm, so the prefill KV cache must be bitwise
        // identical; decode projections are gemv, whose summation
        // order differs, so decode logits/KV are asserted within a
        // small absolute tolerance instead of bitwise, and the
        // greedy argmax must agree at every step. This also proves
        // reused scratch never leaks stale values across layers or
        // tokens (a leak would show up as a large difference).
        let model = synthetic_model(3, 64, 4, 2, 128, 97);
        let mut cache_new = Cache::new(&model, 16);
        let mut cache_old = Cache::new(&model, 16);
        let mut scratch = Scratch::new(&model, 4, 16);
        for (step, tokens) in [&[1u32, 5, 9, 3][..], &[7][..], &[42][..], &[7][..]]
            .iter().enumerate()
        {
            let new = forward(&model, tokens, &mut cache_new, &mut scratch).clone();
            let old = forward_allocating(&model, tokens, &mut cache_old);
            let max_diff = new.iter().zip(old.iter())
                .map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            println!("step {step} tokens={tokens:?} max|logit diff| {max_diff:.3e}");
            assert!(max_diff < 1e-4, "step {step} max logit diff {max_diff}");
            let argmax = |v: &Array1<f32>| v.iter().enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
            assert_eq!(argmax(&new), argmax(&old), "step {step} argmax");
            for li in 0..model.layers.len() {
                for (new_cache, old_cache) in
                    [(&cache_new.k[li], &cache_old.k[li]), (&cache_new.v[li], &cache_old.v[li])]
                {
                    if step == 0 {
                        assert!(new_cache.iter().zip(old_cache.iter())
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                            "prefill KV must be bitwise identical");
                    } else {
                        let kv_diff = new_cache.iter().zip(old_cache.iter())
                            .map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                        assert!(kv_diff < 1e-5, "step {step} layer {li} KV diff {kv_diff}");
                    }
                }
            }
        }
    }

    #[test]
    fn forward_decode_alloc_counts() {
        // 30 layers (SmolLM2-135M layer count; smaller widths, which
        // do not affect the count): one decode forward after a
        // 4-token prefill, counted with the test allocator. Run
        // single-threaded (cargo test -- --test-threads=1).
        let model = synthetic_model(30, 64, 4, 2, 128, 97);
        let mut cache_new = Cache::new(&model, 16);
        let mut cache_old = Cache::new(&model, 16);
        // Scratch construction is a one-time 12 allocations (rope,
        // x/h/attn, scores capacity, q/k/v, gate/up, tmp, logits).
        let before = crate::alloc_count::snapshot();
        let mut scratch = Scratch::new(&model, 4, 16);
        assert_eq!(crate::alloc_count::snapshot() - before, 12);
        // Prefill (t = 4) through the reused Scratch: the only
        // allocations left are the gemm packing buffers, 7 per
        // layer — prefill-only, unchanged by the hoist.
        let before = crate::alloc_count::snapshot();
        let _ = forward(&model, &[1, 5, 9, 3], &mut cache_new, &mut scratch);
        assert_eq!(crate::alloc_count::snapshot() - before, 7 * 30);
        let _ = forward_allocating(&model, &[1, 5, 9, 3], &mut cache_old);
        let before = crate::alloc_count::snapshot();
        let new = forward(&model, &[7], &mut cache_new, &mut scratch);
        let new_allocs = crate::alloc_count::snapshot() - before;
        let new = new.clone();
        // Steady state: a second decode token also allocates nothing.
        let before = crate::alloc_count::snapshot();
        let _ = forward(&model, &[42], &mut cache_new, &mut scratch);
        assert_eq!(crate::alloc_count::snapshot() - before, 0);
        let before = crate::alloc_count::snapshot();
        let old = forward_allocating(&model, &[7], &mut cache_old);
        let old_allocs = crate::alloc_count::snapshot() - before;
        println!("decode forward allocs: old {old_allocs} new {new_allocs}");
        let max_diff = new.iter().zip(old.iter())
            .map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "decode logit diff {max_diff}");
        // Per layer, the allocating form paid 7 matmul-output
        // allocations plus 7 gemm packing allocations (420 over 30
        // layers), plus fixed per-forward buffers. Those fixed
        // buffers were the last 14 per decode token on main before
        // the Scratch hoist (nested rope table 2, x/h/attn 3,
        // q/k/v/gate/up/tmp 6, scores growth 2, logits 1 — measured
        // 428 -> 14 by the t=1 gemv change); hoisting them into
        // caller-owned Scratch takes decode to exactly 0. The
        // preserved allocating forward now counts 427, not 428,
        // because it shares the flattened rope table (1 allocation
        // instead of the nested 2).
        assert_eq!(new_allocs, 0);
        assert_eq!(old_allocs, 427);
        // One projection call each way: allocating `dot` pays for
        // its output buffer plus the gemm packing buffer,
        // `matmul_into` pays only the packing buffer, and the t=1
        // `proj_into`/`gemv_into` path (and ndarray's
        // general_mat_vec_mul) pay nothing.
        let a = Array2::<f32>::zeros((1, 64));
        let w = Array2::<f32>::zeros((128, 64));
        let mut out = Array2::<f32>::zeros((1, 128));
        matmul_into(out.view_mut(), a.view(), w.t());
        let before = crate::alloc_count::snapshot();
        matmul_into(out.view_mut(), a.view(), w.t());
        assert_eq!(crate::alloc_count::snapshot() - before, 1);
        let before = crate::alloc_count::snapshot();
        let dotted = a.dot(&w.t());
        assert_eq!(crate::alloc_count::snapshot() - before, 2);
        assert_eq!(out, dotted);
        proj_into(out.view_mut(), a.view(), w.view());
        let before = crate::alloc_count::snapshot();
        proj_into(out.view_mut(), a.view(), w.view());
        assert_eq!(crate::alloc_count::snapshot() - before, 0);
        let before = crate::alloc_count::snapshot();
        ndarray::linalg::general_mat_vec_mul(
            1.0, &w.view(), &a.row(0), 0.0, &mut out.row_mut(0));
        assert_eq!(crate::alloc_count::snapshot() - before, 0);
    }

    #[test]
    fn forward_scratch_reuse_bitwise() {
        // Hoisting buffers into caller-owned Scratch must not change
        // a single bit: same prefill+decode sequence through one
        // reused Scratch (sized for the 4-token prefill, then reused
        // at t = 1 with stale rows beyond row 0) vs a fresh Scratch
        // per call, then a second, shorter sequence on the reused
        // Scratch after resetting the cache. Logits and the whole
        // KV cache compared bitwise.
        let model = synthetic_model(3, 64, 4, 2, 128, 97);
        let run = |seqs: &[&[u32]], fresh_each_call: bool| {
            let mut cache = Cache::new(&model, 16);
            let mut scratch = Scratch::new(&model, 4, 16);
            let mut all_logits = Vec::new();
            for tokens in seqs {
                if fresh_each_call {
                    scratch = Scratch::new(&model, tokens.len(), 16);
                }
                all_logits.push(forward(&model, tokens, &mut cache, &mut scratch).clone());
            }
            (all_logits, cache)
        };
        let seq: [&[u32]; 4] = [&[1, 5, 9, 3], &[7], &[42], &[7]];
        let (reused_logits, reused_cache) = run(&seq, false);
        let (fresh_logits, fresh_cache) = run(&seq, true);
        for (step, (a, b)) in reused_logits.iter().zip(&fresh_logits).enumerate() {
            assert!(
                a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                "step {step} logits differ reused vs fresh scratch"
            );
        }
        for li in 0..model.layers.len() {
            for (a, b) in [
                (&reused_cache.k[li], &fresh_cache.k[li]),
                (&reused_cache.v[li], &fresh_cache.v[li]),
            ] {
                assert!(
                    a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "layer {li} KV differs reused vs fresh scratch"
                );
            }
        }
        // Shorter second sequence on a scratch that previously held
        // a 4-token prefill: stale rows must not leak.
        let seq2: [&[u32]; 3] = [&[9, 9], &[3], &[3]];
        let mut cache = Cache::new(&model, 16);
        let mut scratch = Scratch::new(&model, 4, 16);
        let _ = forward(&model, &[1, 5, 9, 3], &mut cache, &mut scratch);
        cache.len = 0;
        let mut reused2 = Vec::new();
        for tokens in &seq2 {
            reused2.push(forward(&model, tokens, &mut cache, &mut scratch).clone());
        }
        let (fresh2, _) = run(&seq2, true);
        for (step, (a, b)) in reused2.iter().zip(&fresh2).enumerate() {
            assert!(
                a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()),
                "second sequence step {step} logits differ"
            );
        }
    }

    /// Decode forward with reused vs fresh-per-token `Scratch`:
    /// isolates the allocation + zero-initialisation the hoist
    /// removes. Buffer sizes are SmolLM2-135M decode sizes (hidden
    /// 576, kv width 192, intermediate 1536, t = 1) with vocab
    /// 16384 (logits buffer 64 KiB; the real 49152 vocab would make
    /// the fresh side's zeroing 3x larger) and 2 layers instead of
    /// 30, so the fixed-buffer cost is a larger fraction of the
    /// token than in a real 135M decode — this is not an end-to-end
    /// tok/s claim, and weights/logits stay cache-hot on this VM.
    /// The fresh side constructs `Scratch::new(.., 1, ..)` per token
    /// (12 allocations; the pre-hoist `forward` paid 14 — the nested
    /// rope table's inner Vec and one extra `scores` growth realloc
    /// — so it slightly understates the old cost). Three sides per
    /// trial (reused, fresh, reused as identical-code control),
    /// order rotated, medians reported.
    /// Run: cargo test --release forward_scratch_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn forward_scratch_bench() {
        const TOKENS: usize = 50;
        const TRIALS: usize = 9;
        let model = synthetic_model(2, 576, 9, 3, 1536, 16384);
        let mut cache = Cache::new(&model, 64);
        let mut scratch = Scratch::new(&model, 4, 64);
        let _ = forward(&model, &[1, 5, 9, 3], &mut cache, &mut scratch);
        let pos = cache.len;
        let mut decode_scratch = Scratch::new(&model, 1, 64);

        // Exact allocation counts per decode token, each side.
        cache.len = pos;
        let before = crate::alloc_count::snapshot();
        for _ in 0..10 {
            cache.len = pos;
            let _ = forward(&model, &[7], &mut cache, &mut decode_scratch);
        }
        let reused_allocs = (crate::alloc_count::snapshot() - before) / 10;
        let before = crate::alloc_count::snapshot();
        for _ in 0..10 {
            cache.len = pos;
            let mut fresh = Scratch::new(&model, 1, 64);
            let _ = forward(&model, &[7], &mut cache, &mut fresh);
        }
        let fresh_allocs = (crate::alloc_count::snapshot() - before) / 10;
        println!("allocs/decode token: reused {reused_allocs} fresh-scratch {fresh_allocs}");
        assert_eq!(reused_allocs, 0);
        assert_eq!(fresh_allocs, 12);

        let run_reused = |cache: &mut Cache, scratch: &mut Scratch| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..TOKENS {
                cache.len = pos;
                let logits = forward(&model, &[7], cache, scratch);
                acc += logits[0] + logits[logits.len() - 1];
            }
            (t0.elapsed().as_nanos() as f64 / TOKENS as f64, acc)
        };
        let run_fresh = |cache: &mut Cache| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..TOKENS {
                cache.len = pos;
                let mut fresh = Scratch::new(&model, 1, 64);
                let logits = forward(&model, &[7], cache, &mut fresh);
                acc += logits[0] + logits[logits.len() - 1];
            }
            (t0.elapsed().as_nanos() as f64 / TOKENS as f64, acc)
        };
        let _ = run_reused(&mut cache, &mut decode_scratch);
        let _ = run_fresh(&mut cache);
        let (mut reused_ns, mut fresh_ns, mut ctl_ns) = (Vec::new(), Vec::new(), Vec::new());
        for trial in 0..TRIALS {
            let (r, f, c) = match trial % 3 {
                0 => {
                    let r = run_reused(&mut cache, &mut decode_scratch);
                    let f = run_fresh(&mut cache);
                    let c = run_reused(&mut cache, &mut decode_scratch);
                    (r, f, c)
                }
                1 => {
                    let f = run_fresh(&mut cache);
                    let c = run_reused(&mut cache, &mut decode_scratch);
                    let r = run_reused(&mut cache, &mut decode_scratch);
                    (r, f, c)
                }
                _ => {
                    let c = run_reused(&mut cache, &mut decode_scratch);
                    let r = run_reused(&mut cache, &mut decode_scratch);
                    let f = run_fresh(&mut cache);
                    (r, f, c)
                }
            };
            assert_eq!(r.1.to_bits(), f.1.to_bits(), "checksum mismatch");
            assert_eq!(r.1.to_bits(), c.1.to_bits(), "control checksum mismatch");
            println!(
                "trial {trial}: reused {:.0} ns/token fresh {:.0} ns/token control {:.0} ns/token",
                r.0, f.0, c.0
            );
            reused_ns.push(r.0);
            fresh_ns.push(f.0);
            ctl_ns.push(c.0);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (r, f, c) = (median(&mut reused_ns), median(&mut fresh_ns), median(&mut ctl_ns));
        println!(
            "median ns/token: reused {r:.0} fresh {f:.0} control {c:.0}; fresh/reused {:.3}x, control ratio {:.3}x",
            f / r,
            r / c
        );
    }

    /// SmolLM2-135M decode matmul sequence: per token, 30 layers of
    /// q/k/v/o/gate/up/down at t=1 (hidden 576, kv width 192,
    /// intermediate 1536), silu_mul and both residual adds included,
    /// rms_norm/attention excluded (unchanged by this change). One
    /// layer's weight matrices are reused for all 30 layers, so
    /// weights stay cache-hot unlike a real 135M decode — this
    /// isolates allocation + matmul cost, it is not an end-to-end
    /// tokens/sec claim. Three sides per trial (old, new, old as
    /// identical-code control), order rotated.
    /// Run: cargo test --release matmul_scratch_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn matmul_scratch_bench() {
        const LAYERS: usize = 30;
        const TOKENS: usize = 20;
        const TRIALS: usize = 9;
        let model = synthetic_model(1, 576, 9, 3, 1536, 97);
        let layer = &model.layers[0];
        let h = Array2::from_shape_fn((1, 576), |(_, i)| ((i * 37 % 101) as f32 - 50.0) / 61.0);
        let attn = h.clone();
        let x0 = h.clone();

        let run_old = |x: &mut Array2<f32>| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..TOKENS {
                x.assign(&x0);
                for _ in 0..LAYERS {
                    let q = h.dot(&layer.q_proj.t());
                    let k = h.dot(&layer.k_proj.t());
                    let v = h.dot(&layer.v_proj.t());
                    acc += q[[0, 0]] + k[[0, 0]] + v[[0, 0]];
                    *x += &attn.dot(&layer.o_proj.t());
                    let mut gate = h.dot(&layer.gate_proj.t());
                    let up = h.dot(&layer.up_proj.t());
                    silu_mul(gate.view_mut(), up.view());
                    let mlp = gate.dot(&layer.down_proj.t());
                    *x += &mlp;
                }
                acc += x[[0, 0]] + x[[0, 575]];
            }
            (t0.elapsed().as_nanos() as f64 / TOKENS as f64, acc)
        };
        let mut q = Array2::<f32>::zeros((1, 576));
        let mut k = Array2::<f32>::zeros((1, 192));
        let mut v = Array2::<f32>::zeros((1, 192));
        let mut gate = Array2::<f32>::zeros((1, 1536));
        let mut up = Array2::<f32>::zeros((1, 1536));
        let mut tmp = Array2::<f32>::zeros((1, 576));
        let mut run_new = |x: &mut Array2<f32>| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..TOKENS {
                x.assign(&x0);
                for _ in 0..LAYERS {
                    matmul_into(q.view_mut(), h.view(), layer.q_proj.t());
                    matmul_into(k.view_mut(), h.view(), layer.k_proj.t());
                    matmul_into(v.view_mut(), h.view(), layer.v_proj.t());
                    acc += q[[0, 0]] + k[[0, 0]] + v[[0, 0]];
                    matmul_into(tmp.view_mut(), attn.view(), layer.o_proj.t());
                    *x += &tmp;
                    matmul_into(gate.view_mut(), h.view(), layer.gate_proj.t());
                    matmul_into(up.view_mut(), h.view(), layer.up_proj.t());
                    silu_mul(gate.view_mut(), up.view());
                    matmul_into(tmp.view_mut(), gate.view(), layer.down_proj.t());
                    *x += &tmp;
                }
                acc += x[[0, 0]] + x[[0, 575]];
            }
            (t0.elapsed().as_nanos() as f64 / TOKENS as f64, acc)
        };
        let mut x = x0.clone();
        let _ = run_old(&mut x);
        let _ = run_new(&mut x);
        // Exact allocation count for one token-equivalent each side.
        let before = crate::alloc_count::snapshot();
        let _ = run_old(&mut x);
        let old_allocs = (crate::alloc_count::snapshot() - before) / TOKENS;
        let before = crate::alloc_count::snapshot();
        let _ = run_new(&mut x);
        let new_allocs = (crate::alloc_count::snapshot() - before) / TOKENS;
        println!("allocs/token-equivalent: old {old_allocs} new {new_allocs}");
        let (mut old_ns, mut new_ns, mut ctl_ns) = (Vec::new(), Vec::new(), Vec::new());
        for trial in 0..TRIALS {
            let (o, n, c) = match trial % 3 {
                0 => { let o = run_old(&mut x); let n = run_new(&mut x); let c = run_old(&mut x); (o, n, c) }
                1 => { let n = run_new(&mut x); let c = run_old(&mut x); let o = run_old(&mut x); (o, n, c) }
                _ => { let c = run_old(&mut x); let o = run_old(&mut x); let n = run_new(&mut x); (o, n, c) }
            };
            assert_eq!(o.1.to_bits(), n.1.to_bits(), "checksum mismatch");
            assert_eq!(o.1.to_bits(), c.1.to_bits(), "control checksum mismatch");
            println!(
                "trial {trial}: old {:.0} ns/token new {:.0} ns/token control {:.0} ns/token",
                o.0, n.0, c.0
            );
            old_ns.push(o.0);
            new_ns.push(n.0);
            ctl_ns.push(c.0);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (o, n, c) = (median(&mut old_ns), median(&mut new_ns), median(&mut ctl_ns));
        println!(
            "median ns/token: old {o:.0} new {n:.0} control {c:.0}; speedup {:.3}x, control ratio {:.3}x",
            o / n,
            o / c
        );
    }


    #[test]
    fn gemv_into_within_summation_error_bound() {
        // Decode projection shapes (q/o 576x576, k/v 192x576,
        // gate/up 1536x576, down 576x1536) plus odd/small shapes.
        // NOT bitwise vs the gemm: assert each output stays within
        // the standard summation bound of the f64 reference, and
        // within twice that bound of the gemm result. Destination
        // starts NaN-filled: gemv must overwrite, never accumulate.
        for (dout, din) in [(576, 576), (192, 576), (1536, 576), (576, 1536), (5, 7), (1, 1), (7, 5)] {
            let x = Array1::from_shape_fn(din, |i| ((i * 37 % 101) as f32 - 50.0) / 61.0);
            let w = Array2::from_shape_fn((dout, din), |(r, c)| {
                (((r * din + c) * 53 % 89) as f32 - 44.0) / 977.0
            });
            let gemm = x.view().insert_axis(ndarray::Axis(0)).dot(&w.t());
            let mut out = Array1::from_elem(dout, f32::NAN);
            gemv_into(out.view_mut(), w.view(), x.view());
            let mut max_vs_gemm = 0.0f64;
            let mut max_vs_exact = 0.0f64;
            for r in 0..dout {
                let exact: f64 = w.row(r).iter().zip(x.iter()).map(|(a, b)| *a as f64 * *b as f64).sum();
                let sum_abs: f64 = w.row(r).iter().zip(x.iter())
                    .map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                let bound = 4.0 * din as f64 * f32::EPSILON as f64 * sum_abs + 1e-30;
                assert!((out[r] as f64 - exact).abs() <= bound,
                    "shape {dout}x{din} row {r}: gemv {} exact {exact} bound {bound}", out[r]);
                assert!((out[r] as f64 - gemm[[0, r]] as f64).abs() <= 2.0 * bound,
                    "shape {dout}x{din} row {r}: gemv {} gemm {}", out[r], gemm[[0, r]]);
                max_vs_gemm = max_vs_gemm.max((out[r] as f64 - gemm[[0, r]] as f64).abs());
                max_vs_exact = max_vs_exact.max((out[r] as f64 - exact).abs());
            }
            println!("gemv {dout}x{din}: max|gemv-gemm| {max_vs_gemm:.3e} max|gemv-exact| {max_vs_exact:.3e}");
        }
        // proj_into: t > 1 is the old gemm, bitwise; t = 1 is gemv, bitwise.
        let w = Array2::from_shape_fn((192, 576), |(r, c)| (((r * 576 + c) * 53 % 89) as f32 - 44.0) / 977.0);
        let a5 = Array2::from_shape_fn((5, 576), |(r, c)| (((r * 576 + c) * 37 % 101) as f32 - 50.0) / 61.0);
        let mut out5 = Array2::from_elem((5, 192), f32::NAN);
        let mut ref5 = Array2::from_elem((5, 192), f32::NAN);
        proj_into(out5.view_mut(), a5.view(), w.view());
        matmul_into(ref5.view_mut(), a5.view(), w.t());
        assert!(out5.iter().zip(ref5.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
        let mut out1 = Array2::from_elem((1, 192), f32::NAN);
        proj_into(out1.view_mut(), a5.slice(s![..1, ..]), w.view());
        let mut gemv1 = Array1::from_elem(192, f32::NAN);
        gemv_into(gemv1.view_mut(), w.view(), a5.row(0));
        assert!(out1.row(0).iter().zip(gemv1.iter()).all(|(x, y)| x.to_bits() == y.to_bits()));
        // Exact allocation counts, one decode token's worth of calls
        // (210 = 7 projections x 30 layers) at q shape, plus the
        // ndarray mat-vec alternative for comparison. Single-threaded.
        let x = Array1::from_shape_fn(576, |i| ((i * 37 % 101) as f32 - 50.0) / 61.0);
        let wq = Array2::from_shape_fn((576, 576), |(r, c)| (((r * 576 + c) * 53 % 89) as f32 - 44.0) / 977.0);
        let mut out = Array1::<f32>::zeros(576);
        gemv_into(out.view_mut(), wq.view(), x.view());
        let before = crate::alloc_count::snapshot();
        for _ in 0..210 {
            gemv_into(out.view_mut(), wq.view(), x.view());
        }
        assert_eq!(crate::alloc_count::snapshot() - before, 0, "gemv_into must not allocate");
        let a1 = x.view().insert_axis(ndarray::Axis(0)).to_owned();
        let mut out2 = Array2::<f32>::zeros((1, 576));
        proj_into(out2.view_mut(), a1.view(), wq.view());
        let before = crate::alloc_count::snapshot();
        for _ in 0..210 {
            proj_into(out2.view_mut(), a1.view(), wq.view());
        }
        assert_eq!(crate::alloc_count::snapshot() - before, 0, "proj_into t=1 must not allocate");
        let before = crate::alloc_count::snapshot();
        for _ in 0..210 {
            ndarray::linalg::general_mat_vec_mul(1.0, &wq.view(), &x.view(), 0.0, &mut out.view_mut());
        }
        let vec_allocs = crate::alloc_count::snapshot() - before;
        println!("general_mat_vec_mul allocs per 210 calls: {vec_allocs}");
        assert!(out.iter().all(|v| v.is_finite()));
    }

    /// Decode projection sequence at SmolLM2-135M shape (as
    /// matmul_scratch_bench: 30 layers of q/k/v/o/gate/up/down at
    /// t=1, one layer's weights reused so they stay cache-hot —
    /// isolates kernel + allocation cost, not end-to-end tok/s),
    /// three ways: gemm into scratch (previous main), ndarray
    /// general_mat_vec_mul into scratch, hand-rolled gemv_into,
    /// plus gemm again as identical-code control. Order rotated
    /// per trial, medians reported. Then the lm_head shape
    /// (16384x576, a third of SmolLM2's 49152 vocab) the same way:
    /// allocating dot (previous main) vs vec-mul vs gemv.
    /// Run: cargo test --release gemv_bench -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn gemv_bench() {
        const TOKENS: usize = 20;
        const TRIALS: usize = 9;
        fn proj_mode(mode: usize, mut out: ArrayViewMut2<f32>, a: ArrayView2<f32>, w: ArrayView2<f32>) {
            match mode {
                0 => matmul_into(out, a, w.t()),
                1 => ndarray::linalg::general_mat_vec_mul(
                    1.0, &w, &a.row(0), 0.0, &mut out.row_mut(0)),
                _ => proj_into(out, a, w),
            }
        }
        #[allow(clippy::too_many_arguments)]
        fn run_seq(
            mode: usize, layer: &Layer, h: &Array2<f32>, attn: &Array2<f32>,
            x0: &Array2<f32>, x: &mut Array2<f32>, q: &mut Array2<f32>,
            k: &mut Array2<f32>, v: &mut Array2<f32>, gate: &mut Array2<f32>,
            up: &mut Array2<f32>, tmp: &mut Array2<f32>,
        ) -> (f64, f32) {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..20 {
                x.assign(x0);
                for _ in 0..30 {
                    proj_mode(mode, q.view_mut(), h.view(), layer.q_proj.view());
                    proj_mode(mode, k.view_mut(), h.view(), layer.k_proj.view());
                    proj_mode(mode, v.view_mut(), h.view(), layer.v_proj.view());
                    acc += q[[0, 0]] + k[[0, 0]] + v[[0, 0]];
                    proj_mode(mode, tmp.view_mut(), attn.view(), layer.o_proj.view());
                    *x += &*tmp;
                    proj_mode(mode, gate.view_mut(), h.view(), layer.gate_proj.view());
                    proj_mode(mode, up.view_mut(), h.view(), layer.up_proj.view());
                    silu_mul(gate.view_mut(), up.view());
                    proj_mode(mode, tmp.view_mut(), gate.view(), layer.down_proj.view());
                    *x += &*tmp;
                }
                acc += x[[0, 0]] + x[[0, 575]];
            }
            (t0.elapsed().as_nanos() as f64 / 20.0, acc)
        }
        let model = synthetic_model(1, 576, 9, 3, 1536, 97);
        let layer = &model.layers[0];
        let h = Array2::from_shape_fn((1, 576), |(_, i)| ((i * 37 % 101) as f32 - 50.0) / 61.0);
        let attn = h.clone();
        let x0 = h.clone();
        let mut x = x0.clone();
        let mut q = Array2::<f32>::zeros((1, 576));
        let mut k = Array2::<f32>::zeros((1, 192));
        let mut v = Array2::<f32>::zeros((1, 192));
        let mut gate = Array2::<f32>::zeros((1, 1536));
        let mut up = Array2::<f32>::zeros((1, 1536));
        let mut tmp = Array2::<f32>::zeros((1, 576));
        let mut run = |mode: usize, x: &mut Array2<f32>| {
            run_seq(mode, layer, &h, &attn, &x0, x, &mut q, &mut k, &mut v,
                    &mut gate, &mut up, &mut tmp)
        };
        for mode in 0..3 {
            let _ = run(mode, &mut x);
        }
        for mode in 0..3 {
            let before = crate::alloc_count::snapshot();
            let _ = run(mode, &mut x);
            println!("mode {mode} allocs/token-equivalent: {}",
                     (crate::alloc_count::snapshot() - before) / TOKENS);
        }
        let names = ["gemm", "vec_mul", "gemv", "control"];
        let mut ns: [Vec<f64>; 4] = Default::default();
        for trial in 0..TRIALS {
            let order: [usize; 4] = match trial % 4 {
                0 => [0, 1, 2, 3],
                1 => [1, 2, 3, 0],
                2 => [2, 3, 0, 1],
                _ => [3, 0, 1, 2],
            };
            let mut res = [(0.0f64, 0.0f32); 4];
            for side in order {
                res[side] = run(if side == 3 { 0 } else { side }, &mut x);
            }
            // Control is the same gemm code twice; on this VM its
            // checksum is not bitwise reproducible across calls
            // (observed 4 ulp), so compare within tolerance too.
            let ctl_rel = ((res[3].1 - res[0].1) / res[0].1).abs();
            assert!(ctl_rel < 1e-5, "control checksum rel diff {ctl_rel}");
            for side in 1..3 {
                let rel = ((res[side].1 - res[0].1) / res[0].1).abs();
                assert!(rel < 1e-4, "{} checksum rel diff {rel}", names[side]);
            }
            println!("trial {trial}: gemm {:.0} vec_mul {:.0} gemv {:.0} control {:.0} ns/token",
                     res[0].0, res[1].0, res[2].0, res[3].0);
            for side in 0..4 {
                ns[side].push(res[side].0);
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let m: Vec<f64> = ns.iter_mut().map(|v| median(v)).collect();
        println!("MEDIAN ns/token: gemm {:.0} vec_mul {:.0} gemv {:.0} control {:.0}; \
                  gemm/gemv {:.3}x gemm/vec_mul {:.3}x vec_mul/gemv {:.3}x control ratio {:.3}x",
                 m[0], m[1], m[2], m[3], m[0] / m[2], m[0] / m[1], m[1] / m[2], m[0] / m[3]);

        // lm_head shape: vocab x hidden, single row in.
        const VOCAB: usize = 16384;
        const REPS: usize = 10;
        let embed = Array2::from_shape_fn((VOCAB, 576), |(r, c)| {
            (((r * 576 + c) * 53 % 89) as f32 - 44.0) / 977.0
        });
        let hr = h.row(0).to_owned();
        let mut logits = Array1::<f32>::zeros(VOCAB);
        let mut run_lm = |mode: usize| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..REPS {
                match mode {
                    0 => {
                        let l = hr.dot(&embed.t());
                        acc += l[0] + l[123] + l[VOCAB - 1];
                    }
                    1 => {
                        ndarray::linalg::general_mat_vec_mul(
                            1.0, &embed.view(), &hr.view(), 0.0, &mut logits.view_mut());
                        acc += logits[0] + logits[123] + logits[VOCAB - 1];
                    }
                    _ => {
                        gemv_into(logits.view_mut(), embed.view(), hr.view());
                        acc += logits[0] + logits[123] + logits[VOCAB - 1];
                    }
                }
            }
            (t0.elapsed().as_nanos() as f64 / REPS as f64, acc)
        };
        for mode in 0..3 {
            let _ = run_lm(mode);
        }
        for mode in 0..3 {
            let before = crate::alloc_count::snapshot();
            let _ = run_lm(mode);
            println!("lm_head mode {mode} allocs/rep: {}",
                     (crate::alloc_count::snapshot() - before) / REPS);
        }
        let mut ns: [Vec<f64>; 4] = Default::default();
        for trial in 0..TRIALS {
            let order: [usize; 4] = match trial % 4 {
                0 => [0, 1, 2, 3],
                1 => [1, 2, 3, 0],
                2 => [2, 3, 0, 1],
                _ => [3, 0, 1, 2],
            };
            let mut res = [(0.0f64, 0.0f32); 4];
            for side in order {
                res[side] = run_lm(if side == 3 { 0 } else { side });
            }
            let ctl_rel = ((res[3].1 - res[0].1) / res[0].1).abs();
            assert!(ctl_rel < 1e-5, "lm control checksum rel diff {ctl_rel}");
            for side in 1..3 {
                let rel = ((res[side].1 - res[0].1) / res[0].1).abs();
                assert!(rel < 1e-4, "lm {} checksum rel diff {rel}", names[side]);
            }
            println!("lm trial {trial}: dot {:.0} vec_mul {:.0} gemv {:.0} control {:.0} ns/rep",
                     res[0].0, res[1].0, res[2].0, res[3].0);
            for side in 0..4 {
                ns[side].push(res[side].0);
            }
        }
        let m: Vec<f64> = ns.iter_mut().map(|v| median(v)).collect();
        println!("lm_head MEDIAN ns/rep (vocab {VOCAB}): dot {:.0} vec_mul {:.0} gemv {:.0} control {:.0}; \
                  dot/gemv {:.3}x dot/vec_mul {:.3}x control ratio {:.3}x",
                 m[0], m[1], m[2], m[3], m[0] / m[2], m[0] / m[1], m[0] / m[3]);
    }

}
