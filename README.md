# rasenRT

A complete autoregressive transformer inference loop in one 446-line Rust file. It loads a Llama-style model from Hugging Face safetensors, runs prefill, decodes token by token with a KV cache, samples greedily or with temperature + top-p, and streams the detokenized text. No GPU code, no async, no quantization — just the pipeline, readable end to end.

If you want to understand how local LLM inference actually works before reaching for a production engine, this repo is the whole story.

## Quickstart

```bash
# any Llama-architecture model with tied embeddings works; SmolLM2-135M is 270 MB
hf download HuggingFaceTB/SmolLM2-135M

cargo run --release -- \
  --model ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
  --prompt "The capital of France is"
```

Output (greedy by default):

```
The capital of France is the capital of the country.

The capital of France is the capital of the country.
```

Flags:

| Flag | Default | Meaning |
|---|---|---|
| `--model` | required | Directory with `config.json`, `*.safetensors`, `tokenizer.json` |
| `--prompt` | required | Raw prompt (no chat template) |
| `--max-tokens` | 200 | Stop after this many tokens, or at EOS |
| `--temperature` | 0.0 | 0 = argmax; higher = flatter distribution |
| `--top-p` | 0.9 | Nucleus cutoff for sampled decoding |

## The pipeline

Five stages, each a few dozen lines in `src/main.rs`:

1. **Weight loading** — parse `config.json`, read every tensor out of the safetensors shards into a flat map, and convert BF16 to f32 with one bit shift (`u16 << 16`). bf16 is a truncated f32, so no arithmetic is involved.
2. **Forward pass** — one function: `embed → N × (RMSNorm → attention → RMSNorm → MLP) → final norm → lm_head → logits`. Attention is naive O(n²) with RoPE rotary embeddings and grouped-query attention (query heads share key/value heads). The KV cache is two preallocated arrays per layer that grow by one position per token.
3. **Prefill/decode split** — the prompt runs through the forward pass once, filling the cache. After that, each decode step feeds only the last token; the cache supplies the history, so per-token cost stays flat instead of reprocessing the whole sequence.
4. **Sampling** — argmax for greedy, or softmax with temperature and a top-p (nucleus) filter followed by a weighted coin flip from `rand`.
5. **Tokenizer** — the HF `tokenizers` crate does encode and decode. Chat templates are out of scope; pass raw text.

## What's intentionally missing

This is a teaching tool, so the performance engineering is the point of the omission:

- No backend abstraction — `ndarray` matmuls on CPU. On an Apple Silicon laptop, SmolLM2-135M decodes at ~20 tok/s.
- No fused kernels, no paged attention, no quantization, no speculative decoding.
- No chat sessions, server, CLI framework, or language bindings.
- Models with untied `lm_head` weights need a two-line change in `load_weights`.

## Correctness

Greedy decoding reproduces the Hugging Face reference output token-for-token, and logits match to within fp32 rounding (~1e-5) on the same prompt.

## Requirements

Rust 1.75+, the `hf` CLI for downloads. Runs anywhere `ndarray` compiles.
