//! rasenrt — a minimal autoregressive transformer inference loop.
//!
//! Pipeline: tokenize → prefill → decode loop → sample → detokenize.
//! One file, no backend abstraction: plain `ndarray` matmuls on CPU,
//! naive O(n²) attention with a preallocated KV cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayViewMut2, s};
use rand::Rng;
use safetensors::tensor::{SafeTensors, TensorView};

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

fn rms_norm(x: ArrayView1<f32>, w: ArrayView1<f32>, eps: f32) -> Array1<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (ms + eps).sqrt();
    // One allocation, scaled in place. The old form
    // `x.to_owned() * w.mapv(|v| v * scale)` allocated a second buffer
    // for the scaled weights and made an extra pass over it; this is
    // called 2 * num_layers + 1 times per decode token. The multiply
    // order `x * (w * scale)` is preserved, so results are bitwise
    // identical (asserted in tests).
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

/// Cos/sin pairs for positions `pos_start..pos_start + seq`, indexed
/// `[s][i]` for channel pair `i`. The same values apply to Q and K in
/// every layer, so `forward` builds this once instead of recomputing
/// `powf`/`sin_cos` 2 * num_layers times per token.
fn rope_table(seq: usize, head_dim: usize, pos_start: usize, theta: f32) -> Vec<Vec<(f32, f32)>> {
    let half = head_dim / 2;
    (0..seq)
        .map(|s| {
            let pos = pos_start + s;
            (0..half)
                .map(|i| {
                    let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
                    (pos as f32 * freq).sin_cos()
                })
                .collect()
        })
        .collect()
}

/// In-place rotary position embedding on a [seq, n_heads, head_dim] tensor.
/// Rotates (x[i], x[i + head_dim/2]) pairs — the rotate-half convention.
fn rope(x: &mut Array3<f32>, table: &[Vec<(f32, f32)>]) {
    let (seq, _, head_dim) = x.dim();
    let half = head_dim / 2;
    for s in 0..seq {
        for i in 0..half {
            let (sin, cos) = table[s][i];
            for h in 0..x.dim().1 {
                let a = x[[s, h, i]];
                let b = x[[s, h, i + half]];
                x[[s, h, i]] = a * cos - b * sin;
                x[[s, h, i + half]] = a * sin + b * cos;
            }
        }
    }
}

fn dot(a: ArrayView1<f32>, b: ArrayView1<f32>) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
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
/// (same dot order, same max/exp/sum order, same j-outer
/// accumulation), so results are bitwise identical (asserted in
/// tests).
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

fn forward(model: &Model, tokens: &[u32], cache: &mut Cache) -> Array1<f32> {
    let c = &model.config;
    let t = tokens.len();
    let d = c.hidden_size;
    let n_heads = c.num_attention_heads;
    let n_kv = c.num_key_value_heads;
    let head_dim = d / n_heads;
    let pos = cache.len;
    assert!(pos + t <= cache.k[0].dim().1, "sequence longer than KV cache");

    let rope_table = rope_table(t, head_dim, pos, c.rope_theta);

    // embed
    let mut x = Array2::<f32>::zeros((t, d));
    for (i, &tok) in tokens.iter().enumerate() {
        x.row_mut(i).assign(&model.embed.row(tok as usize));
    }

    // Scratch reused across layers: `h` is fully overwritten by the
    // rms_norm assigns below, `attn` is re-zeroed per layer because
    // attend_head accumulates into it, and `scores` grows once to the
    // longest KV length seen. Hoisting these out of the layer loop
    // removes two more allocations per layer per token.
    let mut h = Array2::<f32>::zeros((t, d));
    let mut attn = Array2::<f32>::zeros((t, d));
    let mut scores: Vec<f32> = Vec::new();

    for (li, layer) in model.layers.iter().enumerate() {
        // --- attention block ---
        for i in 0..t {
            h.row_mut(i)
                .assign(&rms_norm(x.row(i), layer.input_layernorm.view(), c.rms_norm_eps));
        }
        let mut q = h.dot(&layer.q_proj.t()).into_shape_with_order((t, n_heads, head_dim)).unwrap();
        let mut k = h.dot(&layer.k_proj.t()).into_shape_with_order((t, n_kv, head_dim)).unwrap();
        let v = h.dot(&layer.v_proj.t()).into_shape_with_order((t, n_kv, head_dim)).unwrap();
        rope(&mut q, &rope_table);
        rope(&mut k, &rope_table);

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
                    &mut scores,
                    &mut row[hh * head_dim..(hh + 1) * head_dim],
                );
            }
        }
        x += &attn.dot(&layer.o_proj.t());

        // --- MLP block (SwiGLU) ---
        for i in 0..t {
            h.row_mut(i).assign(&rms_norm(
                x.row(i),
                layer.post_attention_layernorm.view(),
                c.rms_norm_eps,
            ));
        }
        let mut gate = h.dot(&layer.gate_proj.t());
        let up = h.dot(&layer.up_proj.t());
        silu_mul(gate.view_mut(), up.view());
        let mlp = gate.dot(&layer.down_proj.t());
        x += &mlp;
    }
    cache.len = pos + t;

    // final norm + lm_head (tied to embeddings)
    let last = rms_norm(x.row(t - 1), model.norm.view(), c.rms_norm_eps);
    last.dot(&model.embed.t())
}

// ---------------------------------------------------------------------------
// Sampling: argmax, or temperature + top-p (nucleus)
// ---------------------------------------------------------------------------

/// Sample one token. `scratch` is caller-owned workspace for the
/// vocabulary-sized probability buffer: hoist one
/// `Vec<(u32, f32)>` out of the decode loop and pass it every token
/// and sampling allocates nothing per token once the buffer has
/// reached vocabulary size (49152 entries = 393216 bytes for
/// SmolLM2-135M, previously allocated and freed every token). Its
/// contents on entry are ignored and on exit are unspecified
/// (reordered by nucleus selection); greedy sampling
/// (`temperature <= 0.0`) does not touch it at all.
fn sample(
    logits: &Array1<f32>,
    temperature: f32,
    top_p: f32,
    rng: &mut impl Rng,
    scratch: &mut Vec<(u32, f32)>,
) -> u32 {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0 as u32;
    }
    temperature_probs_into(logits, temperature, scratch);
    // nucleus: keep the smallest prefix whose cumulative probability
    // reaches top_p, without fully sorting the whole vocabulary
    let kept_len = nucleus_len(scratch, top_p);
    let kept = &scratch[..kept_len];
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
/// pairs in token-id order, written into caller-owned `probs`
/// scratch (cleared first; capacity is retained, so a buffer that
/// has held one vocabulary never reallocates for the same size).
///
/// The old construction collected a separate `scaled` Vec
/// (`logit / temperature` for the whole vocabulary), folded it for
/// the max, then collected `probs` from it with
/// `exp(scaled - max)` — two vocabulary-sized allocations per
/// sampled token. Here the scaled values are collected straight
/// into the `probs` buffer, the max is folded over that buffer,
/// and the exponentiation happens in place: no second buffer
/// written and re-read, each logit divided exactly once. The
/// buffer itself is now caller-owned scratch reused across
/// tokens (see `sample`), so in steady state this allocates
/// nothing.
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
fn temperature_probs_into(logits: &Array1<f32>, temperature: f32, probs: &mut Vec<(u32, f32)>) {
    probs.clear();
    probs.extend(
        logits
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, v / temperature)),
    );
    let max = probs.iter().map(|(_, s)| *s).fold(f32::NEG_INFINITY, f32::max);
    for p in probs.iter_mut() {
        p.1 = (p.1 - max).exp();
    }
    let total: f32 = probs.iter().map(|(_, p)| p).sum();
    for p in probs.iter_mut() {
        p.1 /= total;
    }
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

    let mut cache = Cache::new(&model, prompt_ids.len() + args.max_tokens);
    let mut rng = rand::thread_rng();
    // One probability scratch for the whole generation: sampling
    // reuses it every token instead of allocating ~393 KB/token.
    let mut sample_scratch: Vec<(u32, f32)> = Vec::new();
    let mut generated: Vec<u32> = Vec::new();

    // prefill: one forward pass over the whole prompt
    let t0 = Instant::now();
    let mut next = sample(&forward(&model, &prompt_ids, &mut cache), args.temperature, args.top_p, &mut rng, &mut sample_scratch);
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
            &forward(&model, &[next], &mut cache),
            args.temperature,
            args.top_p,
            &mut rng,
            &mut sample_scratch,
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

    /// Counts heap allocations so benches can report allocs/token
    /// instead of inferring them. Test-only; run benches with
    /// `--test-threads=1` so parallel tests cannot pollute counts.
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
            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
                ALLOCS.fetch_add(1, Ordering::Relaxed);
                System.realloc(ptr, layout, new_size)
            }
        }
        pub fn reset() {
            ALLOCS.store(0, Ordering::Relaxed);
        }
        pub fn get() -> usize {
            ALLOCS.load(Ordering::Relaxed)
        }
    }

    #[global_allocator]
    static GLOBAL: alloc_count::Counting = alloc_count::Counting;

    fn filled(seq: usize, heads: usize, head_dim: usize) -> Array3<f32> {
        Array3::from_shape_fn((seq, heads, head_dim), |(s, h, i)| {
            ((s * 31 + h * 7 + i) as f32).sin()
        })
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = filled(1, 3, 64);
        let orig = x.clone();
        rope(&mut x, &rope_table(1, 64, 0, 10000.0));
        assert_eq!(x, orig);
    }

    #[test]
    fn rope_preserves_pair_norms() {
        let mut x = filled(4, 9, 64);
        let orig = x.clone();
        rope(&mut x, &rope_table(4, 64, 17, 10000.0));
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
        assert_eq!(sample(&logits, 0.0, 1.0, &mut rand::thread_rng(), &mut Vec::new()), 1);
    }

    #[test]
    fn rope_table_matches_old_bitwise() {
        // Q and K shapes, multi-token seq, non-zero start position.
        for (seq, heads) in [(1, 9), (1, 3), (5, 9), (5, 3)] {
            let mut via_table = filled(seq, heads, 64);
            let mut via_old = via_table.clone();
            rope(&mut via_table, &rope_table(seq, 64, 128, 10000.0));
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

    #[test]
    fn rms_norm_matches_old_bitwise() {
        // Decode hidden size (576), plus odd/small lengths, zero and
        // large-magnitude inputs, and a non-contiguous row view like
        // forward() passes.
        for len in [1, 7, 64, 576] {
            let x = Array1::from_shape_fn(len, |i| ((i * 37 % 101) as f32 - 50.0) / 7.0);
            let w = Array1::from_shape_fn(len, |i| 0.5 + (i % 13) as f32 / 11.0);
            assert_eq!(
                rms_norm(x.view(), w.view(), 1e-5),
                rms_norm_old(x.view(), w.view(), 1e-5),
                "len={len}"
            );
        }
        let zeros = Array1::<f32>::zeros(576);
        let w = Array1::from_shape_fn(576, |i| 0.5 + (i % 13) as f32 / 11.0);
        assert_eq!(
            rms_norm(zeros.view(), w.view(), 1e-5),
            rms_norm_old(zeros.view(), w.view(), 1e-5)
        );
        let big = Array1::from_shape_fn(576, |i| if i % 2 == 0 { 1e18 } else { -1e-18 });
        assert_eq!(
            rms_norm(big.view(), w.view(), 1e-5),
            rms_norm_old(big.view(), w.view(), 1e-5)
        );
        let x2 = Array2::from_shape_fn((3, 576), |(r, i)| ((r * 576 + i) as f32).sin());
        assert_eq!(
            rms_norm(x2.row(1), w.view(), 1e-5),
            rms_norm_old(x2.row(1), w.view(), 1e-5)
        );
    }

    /// Old two-allocation implementation, kept only to measure against:
    /// `x.to_owned()` plus `w.mapv(...)`, then an elementwise multiply.
    fn rms_norm_old(x: ArrayView1<f32>, w: ArrayView1<f32>, eps: f32) -> Array1<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        x.to_owned() * w.mapv(|v| v * scale)
    }

    /// SmolLM2-135M decode shape: hidden 576, rms_norm called
    /// 2 * 30 layers + 1 final = 61 times per token. Old/new order
    /// alternates per trial to cancel ordering bias under noisy load.
    /// Run: cargo test --release rms_norm_bench -- --ignored --nocapture
    #[test]
    #[ignore]
    fn rms_norm_bench() {
        const CALLS_PER_TOKEN: usize = 61;
        const ITERS: usize = 10_000;
        let x = Array1::from_shape_fn(576, |i| ((i * 37 % 101) as f32 - 50.0) / 7.0);
        let w = Array1::from_shape_fn(576, |i| 0.5 + (i % 13) as f32 / 11.0);
        let run = |f: fn(ArrayView1<f32>, ArrayView1<f32>, f32) -> Array1<f32>| {
            let mut acc = 0.0f32;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                for _ in 0..CALLS_PER_TOKEN {
                    let y = f(x.view(), w.view(), 1e-5);
                    acc += y[0] + y[575];
                }
            }
            (t0.elapsed(), acc)
        };
        // Warm up allocator/code paths for both.
        let _ = run(rms_norm_old);
        let _ = run(rms_norm);
        for trial in 0..7 {
            let (old, new) = if trial % 2 == 0 {
                let o = run(rms_norm_old);
                let n = run(rms_norm);
                (o, n)
            } else {
                let n = run(rms_norm);
                let o = run(rms_norm_old);
                (o, n)
            };
            assert_eq!(old.1, new.1, "checksum mismatch");
            println!(
                "trial {trial}: old {:?} ({:.0} ns/token, {:.0} ns/call) new {:?} ({:.0} ns/token, {:.0} ns/call) speedup {:.2}x checksum {}",
                old.0,
                old.0.as_nanos() as f64 / ITERS as f64,
                old.0.as_nanos() as f64 / (ITERS * CALLS_PER_TOKEN) as f64,
                new.0,
                new.0.as_nanos() as f64 / ITERS as f64,
                new.0.as_nanos() as f64 / (ITERS * CALLS_PER_TOKEN) as f64,
                old.0.as_secs_f64() / new.0.as_secs_f64(),
                old.1
            );
        }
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
                    rope(&mut q, &table);
                    rope(&mut k, &table);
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

    /// Sampling as of main 110a83a (fused `temperature_probs`
    /// allocating a fresh probs Vec every token), kept only as the
    /// equivalence reference and bench baseline for scratch reuse.
    /// A fresh `Vec::new()` filled by the same
    /// `temperature_probs_into` is the same one-allocation
    /// construction; only buffer ownership differs.
    fn sample_allocating(
        logits: &Array1<f32>,
        temperature: f32,
        top_p: f32,
        rng: &mut impl Rng,
    ) -> u32 {
        if temperature <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0 as u32;
        }
        let mut probs: Vec<(u32, f32)> = Vec::new();
        temperature_probs_into(logits, temperature, &mut probs);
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
                let mut fused: Vec<(u32, f32)> = Vec::new();
                temperature_probs_into(logits, temperature, &mut fused);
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
                    // One scratch reused for every draw, pre-filled
                    // with stale entries: reuse must not leak state
                    // between tokens.
                    let mut scratch: Vec<(u32, f32)> = vec![(u32::MAX, f32::NAN); 3];
                    for draw in 0..draws {
                        let got = sample(logits, temperature, top_p, &mut rng_new, &mut scratch);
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
            let _ = run(sample_allocating);
            for trial in 0..5 {
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["old", "new", "ctl"],
                    1 => ["new", "ctl", "old"],
                    _ => ["ctl", "old", "new"],
                };
                let mut res: [Option<(std::time::Duration, u64)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "new" { run(sample_allocating) } else { run(sample_old) };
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
            let _ = run(sample_allocating);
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
                    let r = if side == "new" { run(sample_allocating) } else { run(sample_prev) };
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

    #[test]
    fn sample_scratch_reuse_allocates_nothing_and_matches() {
        use rand::SeedableRng;
        let logits = logits_case("normal", 49152, 7);
        let mut scratch: Vec<(u32, f32)> = Vec::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        // First call grows the buffer to vocabulary size.
        let _ = sample(&logits, 0.8, 0.9, &mut rng, &mut scratch);
        assert_eq!(scratch.len(), 49152);
        let (ptr, cap) = (scratch.as_ptr(), scratch.capacity());
        assert!(cap >= 49152);
        // Steady state: same buffer, zero allocations, same tokens
        // as the allocating construction on identical RNG streams.
        let mut rng_new = rand::rngs::StdRng::seed_from_u64(123);
        let mut rng_alloc = rand::rngs::StdRng::seed_from_u64(123);
        let mut got = Vec::with_capacity(20);
        alloc_count::reset();
        for _ in 0..20 {
            got.push(sample(&logits, 0.8, 0.9, &mut rng_new, &mut scratch));
        }
        assert_eq!(alloc_count::get(), 0, "steady-state sampling allocated");
        assert_eq!(scratch.as_ptr(), ptr);
        assert_eq!(scratch.capacity(), cap);
        for want in got {
            assert_eq!(want, sample_allocating(&logits, 0.8, 0.9, &mut rng_alloc));
        }
        // A smaller vocabulary reuses the same buffer without
        // shrinking it, and a later full-size call still matches.
        let small = logits_case("normal", 100, 3);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(5);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(5);
        assert_eq!(
            sample(&small, 0.8, 0.9, &mut r1, &mut scratch),
            sample_allocating(&small, 0.8, 0.9, &mut r2)
        );
        assert_eq!(scratch.len(), 100);
        assert_eq!(scratch.capacity(), cap);
        // Greedy sampling leaves the scratch untouched.
        let before = scratch.clone();
        let _ = sample(&logits, 0.0, 0.9, &mut rng, &mut scratch);
        assert_eq!(scratch.len(), before.len());
        assert!(scratch
            .iter()
            .zip(&before)
            .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()));
    }

    /// Whole-`sample()` A/B for scratch reuse: allocating
    /// construction as of main 110a83a (`sample_allocating`, fresh
    /// 49152-entry probs Vec per token) vs reused scratch, plus
    /// allocating again as identical-code control. Same scenarios
    /// and methodology as `sample_fused_bench` (vocab 49152, temp
    /// 0.8, top_p 0.9, synthetic cache-hot logits, identical RNG
    /// seeds, token checksum asserted, side order rotated), and
    /// heap allocations per sample counted via the test allocator.
    /// Run: cargo test --release sample_scratch_bench -- --ignored
    /// --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn sample_scratch_bench() {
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
            // One scratch for the whole scenario, warmed to vocab
            // size before timing, as in the decode loop.
            let mut scratch: Vec<(u32, f32)> = Vec::new();
            let run_alloc = |logits: &Array1<f32>| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(1234);
                let mut acc = 0u64;
                alloc_count::reset();
                let t0 = Instant::now();
                for _ in 0..REPS {
                    acc += sample_allocating(logits, 0.8, 0.9, &mut rng) as u64;
                }
                (t0.elapsed(), acc, alloc_count::get())
            };
            let mut run_reuse = |logits: &Array1<f32>, scratch: &mut Vec<(u32, f32)>| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(1234);
                let mut acc = 0u64;
                alloc_count::reset();
                let t0 = Instant::now();
                for _ in 0..REPS {
                    acc += sample(logits, 0.8, 0.9, &mut rng, scratch) as u64;
                }
                (t0.elapsed(), acc, alloc_count::get())
            };
            let _ = run_alloc(logits);
            let _ = run_reuse(logits, &mut scratch);
            let mut speedups = Vec::new();
            let mut controls = Vec::new();
            let mut alloc_us = Vec::new();
            let mut reuse_us = Vec::new();
            for trial in 0..TRIALS {
                let sides: [&str; 3] = match trial % 3 {
                    0 => ["alloc", "reuse", "ctl"],
                    1 => ["reuse", "ctl", "alloc"],
                    _ => ["ctl", "alloc", "reuse"],
                };
                let mut res: [Option<(std::time::Duration, u64, usize)>; 3] = [None, None, None];
                for side in sides {
                    let r = if side == "reuse" {
                        run_reuse(logits, &mut scratch)
                    } else {
                        run_alloc(logits)
                    };
                    res[match side {
                        "alloc" => 0,
                        "reuse" => 1,
                        _ => 2,
                    }] = Some(r);
                }
                let (alloc, reuse, ctl) = (res[0].unwrap(), res[1].unwrap(), res[2].unwrap());
                assert_eq!(alloc.1, reuse.1, "token checksum mismatch");
                assert_eq!(alloc.1, ctl.1, "control checksum mismatch");
                let per = |d: std::time::Duration| d.as_secs_f64() * 1e6 / REPS as f64;
                let speedup = alloc.0.as_secs_f64() / reuse.0.as_secs_f64();
                let control = alloc.0.as_secs_f64() / ctl.0.as_secs_f64();
                speedups.push(speedup);
                controls.push(control);
                alloc_us.push(per(alloc.0));
                reuse_us.push(per(reuse.0));
                println!(
                    "{name} trial {trial}: alloc {:.0} us/sample ({:.2} allocs/sample) reuse {:.0} us/sample ({:.2} allocs/sample) speedup {:.3}x control(alloc/alloc) {:.3}x",
                    per(alloc.0),
                    alloc.2 as f64 / REPS as f64,
                    per(reuse.0),
                    reuse.2 as f64 / REPS as f64,
                    speedup,
                    control
                );
            }
            let median = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            println!(
                "{name} MEDIAN: alloc {:.0} us/sample reuse {:.0} us/sample speedup {:.3}x control {:.3}x scratch capacity {} entries ({} bytes)",
                median(&mut alloc_us),
                median(&mut reuse_us),
                median(&mut speedups),
                median(&mut controls),
                scratch.capacity(),
                scratch.capacity() * std::mem::size_of::<(u32, f32)>()
            );
        }
    }
}
