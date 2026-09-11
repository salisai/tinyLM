# mini-SLM

A from-scratch **~15.6M parameter decoder-only language model** in pure PyTorch. No `transformers` — every piece (RMSNorm, RoPE, GQA, SwiGLU, hybrid sliding-window attention, training loop) is implemented and documented in `model/`.

It is pretrained on the [salisai/slm-pretrain-corpus](https://huggingface.co/datasets/salisai/slm-pretrain-corpus) — 1.13M documents / ~1.28B tokens of web, textbooks, code, math, and instruction data.

> The shipped `config.yaml` is a **demo-scale run** (5,000 steps ≈ 20.5M tokens). Read [Pick a token budget](#pick-a-token-budget) before a real run.

---

## Architecture choices

| Component | What was chosen | Why |
|---|---|---|
| Overall | Decoder-only, causal next-token prediction | Simplest architecture that learns to generate; no encoder/decoder overhead |
| Size | `d_model=384`, 6 layers, 6 heads (`head_dim=64`), vocab 16k | Trains end-to-end on one consumer GPU in hours; easy to ablate |
| Attention | **GQA**: 6 query heads / 2 KV heads (3:1) | KV cache 3× smaller at inference, quality close to full MHA |
| Attention shape | **Hybrid SWA**: every 4th layer global, rest windowed | Long-context cost stays bounded while a few layers keep global recall |
| Positions | **RoPE**, optional **YaRN** (`rope_scale`) | Relative positions + length extrapolation; YaRN stretches context cheaply |
| Normalization | **Pre-norm RMSNorm** (no mean, no bias) | Cheaper than LayerNorm, stable residual stream (`∂x_out/∂x_in ≈ 1 + …`) |
| FFN | **SwiGLU**, `d_ff = 8/3 · d_model = 1024` | Gating improves quality at equal parameter budget |
| Embeddings | **Tied** input/output weights | Saves 6.1M params (~39% of the model) with no quality loss at this size |
| Biases | None (LLaMA-style) | Fewer params, standard modern practice |
| Tokenizer | Byte-level **BPE**, 16,000 tokens | Handles arbitrary text/code; `<|endoftext|>` used between documents |
| Data | Streamed JSONL → EOS-separated, packed to 512-token windows | Zero disk footprint, every window is full-length, no cross-document attention |

Parameter breakdown: `6.1M` tied embedding + `6 × 1.57M` blocks + final norm ≈ **15,586,176**.

## Training choices

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW, β=(0.9, 0.95), wd=0.1 | Standard for transformers; decoupled weight decay |
| LR schedule | 200-step linear warmup → cosine to 10% | Warmup avoids early divergence; cosine decays for fine convergence |
| Precision | bf16 autocast on CUDA (fp16 + GradScaler supported) | ~2× faster, no loss-scale needed for bf16 |
| Batch | `batch_size=8` × `grad_accum=1`, seq 512 → 4,096 tokens/step | Fits any 8GB+ GPU; raise `grad_accum` for a bigger effective batch |
| Clipping | grad norm 1.0 | Standard stability insurance |
| Validation | 500k tokens reserved from the head of the stream | Held-out loss without a second file |
| Checkpoints | `latest.pt`, `best.pt`, `step_N.pt`, **auto-resume** | Crash-safe long runs; resuming replays the stream prefix exactly |
| Extras | optional W&B, optional HF checkpoint upload (`hf_push_repo`) | Monitoring and durable checkpoints on rented machines |

## Quickstart

```bash
uv sync

# A 16k tokenizer trained on this exact corpus ships in the repo;
# retrain only if you change the corpus (see Tokenizer below).

uv run python main.py train          # data streams straight from Hugging Face
uv run python main.py generate "The transformer architecture"
```

`zstandard` is required to stream the `.zst` corpus and is already in `pyproject.toml`. Without it you get `ValueError: Compression type zstd not supported`.

## Data

```python
from datasets import load_dataset

ds = load_dataset(
    "json",
    data_files="https://huggingface.co/datasets/salisai/slm-pretrain-corpus/resolve/main/final_corpus.jsonl.zst",
    split="train",
    streaming=True,
)
```

The corpus ships as one 1.87 GB zstd JSONL file (~5.36 GB of text). Mix by tokens: general web 53.5%, synthetic textbooks 14.0%, instruction 13.8%, math 9.4%, code 9.3%. `train.py` streams it, tokenizes on the fly, inserts `<|endoftext|>` between documents, and packs fixed 512-token windows.

### Pick a token budget

```
tokens/step = batch_size × max_seq_len × grad_accum

Chinchilla-optimal (~20 tokens/param) : 15.6M × 20  ≈ 310M tokens ≈  75k steps
One full pass over the corpus         : 1.28B tokens            ≈ 312k steps
```

Set `training.max_steps` accordingly. A full epoch is usually overkill for a 15.6M model; 300M–1B tokens is the sweet spot.

## Tokenizer

The shipped `tokenizer/domain_tokenizer.json` was trained on the same corpus the model is pretrained on, streamed directly from Hugging Face.

| Property | Value |
|---|---|
| Type | Byte-level BPE (full byte alphabet, so no `unk` in practice) |
| Vocabulary | **16,000** tokens |
| Training data | `final_corpus.jsonl.zst`, streamed + shuffled (10k-doc buffer), **100,000 documents ≈ 128M tokens** |
| Mix seen | general web, synthetic textbooks, instruction, math, code |
| Compression | **3.99 chars/token** on held-out corpus documents |
| Average document | **1,284 tokens** |
| Round-trip | 30/30 held-out documents decode byte-exact |
| Build time | ~6 min on a 4-core laptop CPU (~1.5GB peak RAM) |

Special tokens (fixed ids):

| Token | Id | Role |
|---|---|---|
| `<|endoftext|>` | 0 | Document separator inserted between packed documents |
| `<|pad|>` | 1 | Padding (unused, windows are always full) |
| `<|unk|>` | 2 | Fallback (never fires — byte-level covers all input) |

Fragmentation on this mixed corpus is healthy: common words are single tokens (`the`, `and`, `model`, `language`, `def`, `int`), while longer words like `transformer` → `trans/form/er` reflect the math/code share.

Retrain it if you change the corpus or vocabulary size:

```bash
# Streams the corpus, trains, then prints compression + round-trip diagnostics
uv run python tokenizer/train_tokenizer.py --source hf --max-docs 200000 --vocab-size 16000

# Train on a local text file instead
uv run python tokenizer/train_tokenizer.py --source local --files data/cleaned_corpus.txt
```

Training reads documents through an iterator, so peak RAM stays low (the BPE merge table is the only large structure). The model's `vocab_size` (`config.yaml → tokenizer.vocab_size`) must match the trained vocabulary.

## Key config knobs (`config.yaml`)

| Key | Meaning |
|---|---|
| `model.window_size` / `model.swa_global_every` | Sliding-window size and global-layer interval (currently 512 / 4; **SWA is a no-op unless seq_len > window_size**) |
| `model.rope_scale` | YaRN factor: `1.0` off, `2.0` doubles usable context |
| `data.source` | `hf` (stream) or `local` (one text file) |
| `data.val_tokens` | Tokens reserved from the stream head for validation |
| `data.max_docs` | Cap documents (great for smoke tests) |
| `data.hf_push_repo` | Optional HF model repo; uploads `latest.pt`/`best.pt` after saves |
| `training.grad_accum` | Effective batch = `batch_size × grad_accum` |
| `training.resume` | `auto`, `false`, or an explicit checkpoint path |
| `training.compile` | `torch.compile` the model |

## Project layout

```
main.py                     CLI: train / generate
train.py                    Streaming + local training loop (AMP, resume, eval)
generate.py                 Temperature / top-k / top-p sampling
config.yaml                 Model, data, training, generation config
model/
  model.py                  miniSLM: embedding → blocks → tied head
  block.py                  Pre-norm transformer block
  attention.py              GQA + causal/SWA masking via SDPA
  rope.py                   RoPE + YaRN scaling
  rmsnorm.py                RMSNorm
  ffn.py                    SwiGLU
tokenizer/
  train_tokenizer.py        Local + HF-streaming BPE training
  domain_tokenizer.json     Trained tokenizer
```

## Known limitations / next steps

- Generation is O(n²) per token — no KV cache yet. Fine at 512 context, the obvious next win.
- Default SWA window equals the sequence length, so all layers behave as full attention. Set `window_size=256` (or raise `max_seq_len` with `rope_scale`) to actually exercise it.
- Fixed-offset chunking can cut sentences mid-way; random-offset batching or document-boundary-aware packing is a quality refinement.

For the full guide to renting a GPU and training the whole model, see [training.md](training.md).
