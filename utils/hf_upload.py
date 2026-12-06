"""
Uploads a trained tinyLM model to the Hugging Face Hub.

Builds a repo folder with:
    model.safetensors   weights (tied embedding stored once)
    config.json         constructor arguments for miniSLM + training info
    tokenizer.json      the BPE tokenizer
    model/*.py          the model source code needed to load the weights
    README.md           model card with metrics and graphs
    plots/, summary.json, samples.md, metrics.jsonl   from report.py

Needs HF_TOKEN (a write token) in the environment.

Usage:
    python hf_upload.py --repo-id <user>/tinyLM --checkpoint-dir checkpoints --report-dir reports
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))

from model import miniSLM  # noqa: E402

BLOCKED_FILES = {
    "hf_upload.py",
    "modal_app.py",
    "prepare_data.py",
    "report.py",
    "train.py",
    "main.py",
    "generate.py",
    "config.yaml",
    ".env",
}


def dataset_repo_from_url(url: str | None) -> str | None:
    m = re.search(r"huggingface\.co/datasets/([^/]+/[^/]+)/", url or "")
    return m.group(1) if m else None


def model_card(repo_id: str, config: dict, summary: dict, dataset_repo: str | None, plots: list[str]) -> str:
    m = config["model_args"]
    lines = ["---", "language:", "- en", "library_name: pytorch", "pipeline_tag: text-generation", "tags:",
             "- small-language-model", "- from-scratch", "- pytorch"]
    if dataset_repo:
        lines += ["datasets:", f"- {dataset_repo}"]
    lines += ["---", "", f"# {repo_id.split('/')[-1]}", ""]
    lines += [
        f"A {summary.get('params', 0) / 1e6:.1f}M-parameter decoder-only language model written from scratch in PyTorch "
        "(RMSNorm, RoPE, grouped-query attention, hybrid sliding-window attention, SwiGLU, tied embeddings).",
        "",
        "## Architecture",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| d_model | {m['d_model']} |",
        f"| layers | {m['n_layers']} |",
        f"| query / KV heads | {m['n_heads']} / {m['n_kv_heads']} |",
        f"| context length | {m['max_seq_len']} |",
        f"| sliding window | {m.get('window_size')} (every {m.get('swa_global_every')}th layer global) |",
        f"| vocab | {m['vocab_size']} (byte-level BPE) |",
        "",
    ]
    if summary:
        lines += [
            "## Training results",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Tokens trained | {summary['tokens_trained'] / 1e9:.2f}B |",
            f"| Steps | {summary['steps']:,} |",
            f"| Hardware | {summary.get('device')} ({summary.get('precision')}) |",
            f"| Training time | {summary['train_time_hours']:.2f} h |",
            f"| Validation loss | {summary['val_loss']:.4f} |",
            f"| Validation perplexity | {summary['val_perplexity']:.2f} |",
            f"| Bits per byte | {summary['val_bits_per_byte']:.4f} |",
            f"| Next-token top-1 accuracy | {summary['val_top1_accuracy'] * 100:.2f}% |",
            "",
        ]
    for name in plots:
        lines += [f"![{name[:-4]}](plots/{name})", ""]
    lines += [
        "## Usage",
        "",
        "```python",
        "import json, sys, torch",
        "from huggingface_hub import snapshot_download",
        "from safetensors.torch import load_model",
        "from tokenizers import Tokenizer",
        "",
        f'path = snapshot_download("{repo_id}")',
        'sys.path.insert(0, f"{path}/model")',
        "from model import miniSLM",
        "",
        'cfg = json.load(open(f"{path}/config.json"))',
        'model = miniSLM(**cfg["model_args"]).eval()',
        'load_model(model, f"{path}/model.safetensors")',
        'tok = Tokenizer.from_file(f"{path}/tokenizer.json")',
        "",
        'ids = torch.tensor([tok.encode("The theory of evolution").ids])',
        "for _ in range(50):",
        "    logits = model(ids[:, -model.max_seq_len:])[:, -1] / 0.8",
        "    ids = torch.cat([ids, torch.multinomial(logits.softmax(-1), 1)], dim=1)",
        "print(tok.decode(ids[0].tolist()))",
        "```",
        "",
        "Sample generations are in `samples.md`; the full training log is `metrics.jsonl`.",
        "",
    ]
    return "\n".join(lines)


def upload(
    repo_id: str,
    checkpoint_dir: str | Path,
    report_dir: str | Path | None = None,
    private: bool = True,
    include_checkpoint: bool = False,
    dataset_url: str | None = None,
    token: str | None = None,
) -> str:
    from huggingface_hub import HfApi
    from safetensors.torch import save_model

    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Put HF_TOKEN=<your write token> in .env")
    checkpoint_dir = Path(checkpoint_dir)
    report_dir = Path(report_dir) if report_dir else None
    ckpt_path = next((checkpoint_dir / n for n in ("best.pt", "latest.pt") if (checkpoint_dir / n).exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"No best.pt or latest.pt in {checkpoint_dir}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tokenizer_path = ROOT / ckpt["config"]["tokenizer"]["path"]
    from tokenizers import Tokenizer

    vocab_size = Tokenizer.from_file(str(tokenizer_path)).get_vocab_size()
    model_args = {"vocab_size": vocab_size, **ckpt["config"]["model"]}
    model = miniSLM(**model_args)
    model.load_state_dict(ckpt["model_state_dict"])

    summary = {}
    if report_dir and (report_dir / "summary.json").exists():
        summary = json.loads((report_dir / "summary.json").read_text())

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        save_model(model, str(stage / "model.safetensors"))
        config = {
            "architecture": "miniSLM",
            "model_args": model_args,
            "tie_word_embeddings": True,
            "checkpoint": ckpt_path.name,
            "step": ckpt.get("step"),
            "tokens_seen": ckpt.get("tokens_seen"),
            "val_loss": ckpt.get("val_loss"),
        }
        (stage / "config.json").write_text(json.dumps(config, indent=2))
        shutil.copy(tokenizer_path, stage / "tokenizer.json")
        (stage / "model").mkdir()
        for f in (ROOT / "model").glob("*.py"):
            shutil.copy(f, stage / "model" / f.name)

        plots = []
        if report_dir and report_dir.exists():
            for name in ("summary.json", "samples.md", "metrics.jsonl", "results.md"):
                if (report_dir / name).exists():
                    shutil.copy(report_dir / name, stage / name)
            if (report_dir / "plots").exists():
                shutil.copytree(report_dir / "plots", stage / "plots")
                plots = sorted(p.name for p in (stage / "plots").glob("*.png"))
                if "overview.png" in plots:
                    plots = ["overview.png"] + [p for p in plots if p != "overview.png"]
        if include_checkpoint:
            (stage / "checkpoints").mkdir()
            shutil.copy(ckpt_path, stage / "checkpoints" / ckpt_path.name)

        (stage / "README.md").write_text(
            model_card(repo_id, config, summary, dataset_repo_from_url(dataset_url), plots), encoding="utf-8"
        )

        leaked = [p.name for p in stage.rglob("*") if p.name in BLOCKED_FILES]
        if leaked:
            raise RuntimeError(f"Refusing to upload project scripts: {leaked}")

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=sorted(BLOCKED_FILES) + [f"**/{n}" for n in sorted(BLOCKED_FILES)],
            commit_message=f"Upload tinyLM ({ckpt_path.name}, step {ckpt.get('step')})",
        )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded to {url} ({'private' if private else 'public'})")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload tinyLM to the Hugging Face Hub")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--include-checkpoint", action="store_true")
    args = parser.parse_args()
    upload(args.repo_id, args.checkpoint_dir, args.report_dir, private=not args.public,
           include_checkpoint=args.include_checkpoint)
