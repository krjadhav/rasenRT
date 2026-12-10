# rasenRT

I wrote this to understand how LLM inference actually works — not to use it, and nobody else should either. It's one 446-line Rust file (`src/main.rs`) that loads a real model from Hugging Face safetensors and generates text, and every stage of the pipeline is small enough to hold in your head at once.

If you've used `llama.cpp` or `ollama` and wondered what's underneath, this is my attempt to find out.

## Running it

```bash
hf download HuggingFaceTB/SmolLM2-135M   # 270 MB, Llama-style 135M model

cargo run --release -- \
  --model ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
  --prompt "The capital of France is"
```

Greedy by default; `--temperature 0.8 --top-p 0.95` switches to nucleus sampling. On my machine it decodes at ~20 tok/s on CPU.

## A walk through the pipeline

Text goes in, text comes out. Between those two points there are exactly five stages, in this order.

### 1. Weight loading — `src/main.rs:54`

A model on disk is just two things: `config.json` (dimensions and hyperparameters, deserialized into `Config`) and `model.safetensors` (the numbers). Safetensors is a flat binary format — an 8-byte JSON header describing each tensor's name, shape, dtype, and byte offset, followed by the raw bytes. I read each tensor into an `ndarray` array and drop the rest.

The one trick: the weights are bfloat16, and Rust has no bf16 type. It turns out you don't need one. A bf16 value is just the top half of an f32, so decoding is `u16 → u32 << 16 → f32::from_bits`, one bit shift, no arithmetic.

### 2. The forward pass — `src/main.rs:202`

This is the whole network in one function:

```
embed → N × (RMSNorm → attention → RMSNorm → MLP) → final norm → lm_head → logits
```

Each piece is the simplest version that works:

- **RMSNorm** (`:171`) normalizes a vector by the root mean square of its elements — no mean subtraction, just `x / sqrt(mean(x²) + ε) * weight`. That's the whole trick.
- **Attention** (`:202`) projects the input into queries, keys, values, rotates q and k with RoPE, and scores every query against every cached key. O(n²), no flash attention, no fused kernels — three nested loops and a softmax. Grouped-query attention falls out naturally: 9 query heads share 3 key/value heads, so query head *h* reads from KV head *h / 3*.
- **The KV cache** (`struct Cache`, `:146`) is two arrays per layer, preallocated to the maximum sequence length: one for keys, one for values. Each forward pass appends its positions and reads everything before them. Because the cache can only contain positions ≤ the current query's, causality is automatic — there's no mask anywhere in the code.
- **The MLP** is SwiGLU: `down(silu(gate(x)) * up(x))`. Two matrices project up to 4× the width, the gate branch squashes through silu, the two are multiplied elementwise, and a third matrix projects back down.
- **The lm_head** is the embedding matrix transposed — SmolLM2 ties them, so the same weights that turn tokens into vectors turn the final vector back into per-token scores (logits).

### 3. Prefill, then decode — `src/main.rs:388`

This split is the single most important idea in inference, and it's tiny:

- **Prefill**: run the whole prompt through the forward pass in one go. This fills the KV cache with the prompt's keys and values. Cost: one pass over n tokens.
- **Decode**: run exactly one token at a time. The new token's key and value get appended to the cache; the attention reads the cache instead of recomputing history. Cost: flat per token, no matter how long the conversation gets.

Without the cache, generating token #100 would re-run all 99 previous tokens every step. With it, each step is one embedding lookup and one row through the network.

### 4. Sampling — `src/main.rs:298`

Logits are arbitrary scores; sampling turns them into a token. Greedy is `argmax`. For temperature + top-p: divide the logits by the temperature (higher = flatter = more random), softmax, sort descending, keep the smallest set of tokens whose probabilities sum past `top_p`, renormalize, and roll a weighted die. About 40 lines with `rand`.

### 5. Tokenizer

The one thing I didn't write — the HF `tokenizers` crate does encode and decode. Everything interesting about tokenization (BPE merges, byte fallbacks, special tokens) lives behind `encode()` and `decode()`, which is a fair trade for a toy. No chat template; raw prompts only.

## What I got wrong (and how I found out)

I verified this against the Hugging Face reference implementation, and my first version was confidently, silently wrong. Three bugs, in order of discovery:

1. **SwiGLU operand mixup.** I applied silu to `up` instead of `gate`. Both branches are the same shape, everything compiled, and the output was grammatical-looking garbage — the worst kind of bug. A layer-by-layer numeric diff against HF found it: gate/up matched to 5 decimals, the MLP output didn't.
2. **The RoPE convention.** RoPE rotates pairs of channels, but *which* pairs is a coin flip per model family. I rotated adjacent channels `(x[2i], x[2i+1])`; SmolLM2 rotates split halves `(x[i], x[i+32])`. The config field `rope_interleaved: false` is the tell — "not interleaved" means split-half. Wrong pairing scrambles position information, and attention quietly degrades.
3. **A Python aliasing trap during debugging.** While porting the math to PyTorch to compare intermediate values, I wrote `a, b = t[..., i], t[..., i+half]` — both *views* into the tensor — then wrote `t[..., i] = a*cos - b*sin`, which mutates `a` in place before I use it in the second half of the rotation. The Rust code was immune (`x[[i]]` copies), which made the port and the original disagree for an embarrassingly long time.

The debugging method was the same each time: reproduce one layer's math in PyTorch, print three numbers from each side, find the first stage that disagrees. Final state: logits match HF to ~1e-5 and greedy decoding reproduces the reference output token-for-token.

## Deliberately missing

Everything that makes inference *fast* rather than *correct*: GPU kernels, quantization, paged attention, speculative decoding, batching, streaming. The performance engineering in a production engine is genuinely hard; the correctness skeleton, it turns out, fits in a file you can read over coffee.
