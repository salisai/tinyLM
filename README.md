# tinyLM 

A **15.6M-parameter decoder-only language model written from scratch in PyTorch**. No `transformers` library: every component (RMSNorm, RoPE with YaRN, grouped-query attention, hybrid sliding-window attention, SwiGLU, tied embeddings, the training loop and the sampler) is a short, readable file in `model/`.

It was trained on **1.31B tokens** of [salisai/slm-pretrain-corpus](https://huggingface.co/datasets/salisai/slm-pretrain-corpus) in **1.37 hours on one NVIDIA A10G** (Modal). It reaches a **validation perplexity of 21.1**.


![Training overview](assets/plots/overview.png)

## Results

| Metric | Value |
|---|---|
| Parameters | 15,586,176 |
| Tokens trained | 1.31B (84 tokens/param, 1.07 epochs) |
| Steps | 10,000 × 131,072 tokens |
| Hardware | 1 × NVIDIA A10G, bf16 |
| Training time | 1.37 h |
| Throughput (median) | 267,146 tokens/s |
| Validation loss | **3.049** nats/token |
| Validation perplexity | **21.1** |
| Bits per byte | 1.125 |
| Next-token top-1 accuracy | 43.3% |

Validation loss at a few steps: 4.35 at step 500, 3.65 at 1k, 3.41 at 2k, 3.19 at 5k, 3.10 at 7.5k and **3.05 at 10k**. It was still falling at the end of the run.

<table>
<tr>
<td><img src="assets/plots/loss.png" alt="Training and validation loss"></td>
<td><img src="assets/plots/perplexity.png" alt="Validation perplexity"></td>
</tr>
<tr>
<td><img src="assets/plots/lr.png" alt="Learning-rate schedule"></td>
<td><img src="assets/plots/grad_norm.png" alt="Gradient norm"></td>
</tr>
</table>

## Architecture

![miniSLM architecture](assets/architecture/architecture.png)

| Component | Choice | Why |
|---|---|---|
| Model type | Decoder-only, next-token prediction | The simplest setup that learns to generate text |
| Size | `d_model` 384, 6 blocks, context 512 | Trains end to end on one 24 GB GPU in under 2 hours |
| Tokenizer | Byte-level BPE, 16,000 tokens | No unknown tokens. The embedding stays at 39% of the model; 32k would take over half |
| Normalisation | Pre-norm **RMSNorm** | Clean residual path, stable at lr 1.5e-3. Cheaper than LayerNorm |
| Attention | **GQA**: 6 query heads, 2 KV heads | 3× smaller KV cache and 1.18M fewer parameters, with quality close to full multi-head |
| Attention layout | **Hybrid**: blocks 0 and 4 global, blocks 1, 2, 3, 5 sliding-window (312) | Local layers cost O(T·W); global layers keep long-range access (Mistral / Gemma style) |
| Positions | **RoPE**, optional **YaRN** (`rope_scale`) | Relative positions with zero parameters; YaRN allows longer contexts later |
| Feed-forward | **SwiGLU**, hidden size 1,024 (8/3 × 384) | Gated FFNs beat ReLU/GELU at equal parameter count |
| Output head | **Tied** to the token embedding | Saves 6.14M parameters (a 39% larger model otherwise) |
| Biases | None | Fewer parameters, no quality loss (LLaMA-style) |
| Init | N(0, 0.02), with `o_proj` and `w2` scaled by 1/√(2·n_layers) | Keeps the residual stream's variance flat across depth (GPT-2) |

### Grouped-query attention

![Grouped-query attention](assets/architecture/gqa.png)

### Hybrid sliding-window attention

![Attention masks](assets/architecture/attention_masks.png)

Global blocks call `scaled_dot_product_attention(is_causal=True, enable_gqa=True)`, so PyTorch can use the FlashAttention kernel. Window blocks pass a precomputed boolean band mask.

At 512 tokens the window layers save little compute. The layout really pays off once `max_seq_len` grows; see the PDF, section 3.5.

### RoPE and SwiGLU

![RoPE](assets/architecture/rope.png)

![SwiGLU](assets/architecture/swiglu.png)

### Parameter budget

![Parameter breakdown](assets/architecture/parameters.png)

| Component | Parameters |
|---|---|
| Token embedding / LM head (tied) | 6,144,000 |
| Attention (Q, K, V, O) × 6 | 2,359,296 |
| SwiGLU FFN × 6 | 7,077,888 |
| RMSNorm scales | 4,992 |
| **Total** | **15,586,176** |

## Data and training pipeline

![Pipeline](assets/architecture/pipeline.png)

**Corpus.** 1,131,717 documents, 1.87 GB compressed (5.36 GB of text). By tokens: web 53.5%, synthetic textbooks 14.0%, instruction 13.8%, math 9.4%, code 9.3%.

**Cleaning** (`prepare_data.py`) does four things:
- drops documents over 100k characters
- drops highly repetitive documents (zlib ratio below 0.12)
- drops mostly non-ASCII documents
- strips license headers from code

**Tokenize once.** Every document is tokenized a single time, followed by `<|endoftext|>`, into flat `uint16` files: `train.bin` holds 1,226,028,533 tokens and `val.bin` holds 655,035. Validation documents are sampled at random across the whole corpus.

**Training** reads non-overlapping 512-token windows from a memory-map, in a seeded random order. The sampler state is saved in each checkpoint, so resuming continues exactly where the run stopped.

| Setting | Value |
|---|---|
| Optimizer | AdamW (fused), β = (0.9, 0.95), weight decay 0.1 on matrices only |
| Learning rate | 1.5e-3 peak, 500-step warmup, cosine decay to 1.5e-4 |
| Batch | 64 × 512 × 4 grad-accum = 131,072 tokens/step |
| Steps | 10,000 |
| Precision | bf16 autocast, TF32 matmuls, `torch.compile` |
| Gradient clipping | 1.0 |
| Eval / checkpoints | every 500 / 1,000 steps, auto-resume |

## Samples

Temperature 0.8, top-k 50, top-p 0.9 (more in [`assets/samples.md`](assets/samples.md)):

> **Once upon a time**, there was a small town named Ciricidae. […] One sunny afternoon, a group of friendly bees came across a small group of tiny penguins. The bees were so curious they could talk to each other in their favorite language.

> **Human: What is photosynthesis? Assistant:** Photosynthesis is a process by which plants produce light and nutrients, which are essential for photosynthesis. The production of energy is essential for the growth and development of plants.

The model writes fluent, well-structured English, code and chat turns, but its facts and reasoning are unreliable. That is expected at 15.6M parameters.

## Quickstart

### Local

```bash
uv sync
uv run python main.py generate --checkpoint checkpoints/best.pt "Once upon a time"
uv run python main.py train          # uses config.yaml; needs data/tokenized/*.bin from prepare_data.py
```

### On Modal (how this model was trained)

Put `HF_TOKEN=<your write token>` in `.env`. It is git-ignored and never uploaded to the image. Then run:

```bash
uv run modal run utils/modal_app.py::prepare --smoke     # optional 2-minute check of the data step
uv run modal run utils/modal_app.py::train --smoke       # optional 60-step GPU check
uv run modal run utils/modal_app.py::prepare             # download, clean, tokenize -> Modal volume
uv run modal run --detach utils/modal_app.py::train      # train on an A10G, then write the report
uv run modal run utils/modal_app.py::download            # graphs + metrics -> ./assets
uv run modal run utils/modal_app.py::upload --repo-id <user>/tinyLM   # private HF repo (add --public)
```

Rerunning `train` resumes from the latest checkpoint on the volume.

### Load from the Hugging Face Hub

```python
import json, sys, torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_model
from tokenizers import Tokenizer

path = snapshot_download("salisai/tinyLM")
sys.path.insert(0, f"{path}/model")
from model import miniSLM

cfg = json.load(open(f"{path}/config.json"))
model = miniSLM(**cfg["model_args"]).eval()
load_model(model, f"{path}/model.safetensors")
tok = Tokenizer.from_file(f"{path}/tokenizer.json")

ids = torch.tensor([tok.encode("The theory of evolution").ids])
print(tok.decode(model.generate(ids, max_new_tokens=60, temperature=0.8)[0].tolist()))
```


## Limitations and next steps

- **No KV cache** in generation yet. GQA already makes that cache 3× smaller.
- **Sliding windows don't pay off at 512 tokens.** A longer context with YaRN would show the benefit.
- **Windows can span two documents.** Attention is not blocked at `<|endoftext|>`; document masking would fix this.
- **Single run, no ablations.** Next to try: GQA vs MHA, hybrid vs all-global attention, a 32k vocabulary, and a 2–3× longer run.
- **Evaluation is perplexity only.** Small benchmarks such as HellaSwag or LAMBADA, or a short instruction-tuning stage, would show more.

## References

Vaswani et al. 2017 (Transformer) · Radford et al. 2019 (GPT-2) · Zhang & Sennrich 2019 (RMSNorm) · Shazeer 2020 (GLU variants) · Su et al. 2021 (RoPE) · Hoffmann et al. 2022 (Chinchilla) · Touvron et al. 2023 (LLaMA) · Ainslie et al. 2023 (GQA) · Jiang et al. 2023 (Mistral) · Peng et al. 2023 (YaRN) · Gemma Team 2024–25 (Gemma 2/3)
