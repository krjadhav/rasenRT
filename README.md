# RasenRT — a small language model inference engine in Rust

I thought it would be interesting to build my own inference engine from scratch, mainly to understand how it works under the hood. Previously, I'd pick a model from Hugging Face and try to optimize the pipeline by changing model parameters or improving the harness. I rarely touched the code that actually predicts the next token. With coding agents around to give me hints when I get stuck, I wanted to try writing that part myself.

I wanted something small enough to download and run on my Mac. I chose SmolLM2-135M, a pretrained model with 135 million parameters. Its weights take about 270 MB to download. I can run the whole inference loop on the CPU and check each step against Hugging Face Transformers.

### Part 1: The easy way (Hugging Face Transformers)

Before writing the engine, I wanted a reference answer for a simple prompt. SmolLM2-135M is a base model, so I give it the start of a sentence to complete. With PyTorch and Transformers installed, this generates up to 20 new tokens, always choosing the token with the highest score.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-135M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
inputs = tokenizer("The capital of France is", return_tensors="pt")

with torch.inference_mode():
    tokens = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

### Part 2: From scratch

I kept the Hugging Face tokenizer and wrote the model and generation loop in Rust. The whole engine lives in [src/main.rs](src/main.rs). To run the same prompt, use the Hugging Face CLI to download the three files the engine reads, then pass their directory to Cargo.

```sh
model_dir="$(hf download HuggingFaceTB/SmolLM2-135M config.json tokenizer.json model.safetensors)"
cargo run --release -- --model "$model_dir" --prompt "The capital of France is" --max-tokens 20
```

The tokenizer turns the prompt into token IDs. For each ID, the engine looks up a row in the model's embedding table. Those rows pass through each transformer layer, where attention mixes in information from earlier tokens and a feed-forward network updates each token's representation. SmolLM2 reuses its embedding table at the output. Multiplying the final position's normalized vector by that table's transpose gives me one score, or *logit*, for every possible next token.

The simplest way to keep generating would be to append the winning token to the prompt and run the whole thing again. But the earlier tokens can only attend to themselves and what came before them. Their keys and values are already computed, so I can keep those around for the next step. That's the KV cache.

In the Rust implementation, the first call to `forward` processes the whole prompt and fills the cache. That step is called *prefill*. Once I've picked the first new token, the input to the next call is just that token's ID. These are the two calls from the generation loop.

```rust
// Prefill
forward(&model, &prompt_ids, &mut cache)

// Decode one more position
forward(&model, &[next], &mut cache)
```

Each layer appends the new key and value to its cache. Attention still reads the earlier entries, so a longer context costs more per token. The engine prints each token as it goes and stops at the end-of-sequence token or the requested limit. It reports prefill time and decode tokens per second separately. Greedy decoding is the default. To sample from the model, add `--temperature 0.8 --top-p 0.95` to the Cargo command.

The hardest part was telling whether my math was right. In my first pass at the feed-forward network, I applied SiLU to the wrong projection. Both projections had the same shape, so the code compiled and generated text. Comparing intermediate values with Transformers showed me exactly where the outputs started to diverge. I found a similar issue with rotary position embeddings. SmolLM2 pairs a channel in the first half of each attention head with its counterpart in the second half. I'd paired adjacent channels. After fixing those two details, greedy decoding matched the reference token for token on the prompt I checked.
