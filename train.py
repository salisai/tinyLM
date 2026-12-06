"""
Training loop for tinyLM

Two data modes, selected by `data.source` in config.yaml:

    "bin"   reads the pre-tokenized uint16 files written by prepare_data.py
            (run it once first). Training samples non-overlapping 512-token
            windows in a seeded random order across the whole file via
            np.memmap, so no tokenization happens during training. Resuming
            jumps straight to the right position in that order.

    "local" reads one local text file fully into memory, tokenizes it, and
            splits it into train/val windows.

Features: bf16/fp16 autocast, gradient accumulation, warmup + cosine LR,
gradient clipping, periodic eval/checkpointing, auto-resume, wandb logging.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from model import miniSLM  # noqa: E402
from tokenizer.train_tokenizer import load_tokenizer  # noqa: E402

EOS_TOKEN = "<|endoftext|>"
AMP_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass
class TrainConfig:
    model: dict
    tokenizer: dict
    data: dict
    training: dict


def load_config(path: str | Path = "config.yaml") -> TrainConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return TrainConfig(
        model=raw["model"],
        tokenizer=raw["tokenizer"],
        data=raw.get("data", {}),
        training=raw["training"],
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_context(device: torch.device, tcfg: dict):
    enabled = bool(tcfg.get("amp", False)) and device.type == "cuda"
    dtype = AMP_DTYPES.get(str(tcfg.get("amp_dtype", "bf16")).lower(), torch.bfloat16)
    if dtype == torch.float32:
        enabled = False
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=enabled), enabled, dtype


class TokenChunkDataset(Dataset):
    """Non-overlapping fixed-length windows from a 1-D token stream."""

    def __init__(self, token_ids, seq_len: int):
        if len(token_ids) <= seq_len:
            raise ValueError(
                f"Need more than {seq_len} tokens for training, got {len(token_ids)}."
            )
        self.data = torch.as_tensor(np.asarray(token_ids, dtype=np.int64))
        self.seq_len = seq_len
        self.n_chunks = (len(token_ids) - seq_len) // seq_len

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        x = self.data[start:end]
        y = self.data[start + 1 : end + 1]
        return x, y


class MemmapWindowDataset(Dataset):
    """
    Non-overlapping `seq_len` windows read lazily from a flat uint16 token
    file. The file is opened with np.memmap on first access (per DataLoader
    worker), so only the bytes a window needs are read and the OS page cache
    keeps hot data in RAM.
    """

    def __init__(self, path: str | Path, seq_len: int, dtype=np.uint16):
        self.path = str(path)
        self.seq_len = seq_len
        self.dtype = np.dtype(dtype)
        self.n_tokens = os.path.getsize(self.path) // self.dtype.itemsize
        if self.n_tokens <= seq_len:
            raise ValueError(
                f"{self.path} has {self.n_tokens} tokens; need more than {seq_len}."
            )
        self.n_windows = (self.n_tokens - 1) // seq_len
        self._data = None

    def __getstate__(self):
        # Don't pickle an open memmap into worker processes.
        state = self.__dict__.copy()
        state["_data"] = None
        return state

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._data is None:
            self._data = np.memmap(self.path, dtype=self.dtype, mode="r")
        start = idx * self.seq_len
        chunk = torch.from_numpy(
            self._data[start : start + self.seq_len + 1].astype(np.int64)
        )
        return chunk[:-1], chunk[1:]


class ResumableRandomSampler(Sampler[int]):
    """
    Endless stream of window indices: epoch e is a fresh random permutation
    seeded with (seed + e). Every window is seen exactly once per epoch.

    Setting `start` (a count of samples already consumed) before iterating
    resumes at exactly that point in the sequence, with no data replay.
    """

    def __init__(self, n: int, seed: int):
        self.n = n
        self.seed = seed
        self.start = 0

    def __iter__(self):
        epoch, offset = divmod(self.start, self.n)
        while True:
            g = torch.Generator()
            g.manual_seed(self.seed + epoch)
            perm = torch.randperm(self.n, generator=g)
            yield from perm[offset:].tolist()
            epoch += 1
            offset = 0


def tokenize_corpus(path: str | Path, tokenizer) -> list[int]:
    text = Path(path).read_text(encoding="utf-8")
    return tokenizer.encode(text).ids


def split_token_stream(
    token_ids: list[int], val_split: float
) -> tuple[list[int], list[int]]:
    split_idx = int(len(token_ids) * (1.0 - val_split))
    return token_ids[:split_idx], token_ids[split_idx:]


def get_eos_id(tokenizer) -> int:
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    return 0 if eos_id is None else eos_id


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_bin_data(
    cfg: TrainConfig, tokenizer, tokenizer_path: Path
) -> tuple[MemmapWindowDataset, np.ndarray]:
    """
    Opens the files written by prepare_data.py: train.bin as a memmapped
    window dataset, val.bin loaded into memory (it is small).
    """
    bin_dir = Path(cfg.data.get("bin_dir", "data/tokenized"))
    if not bin_dir.is_absolute():
        bin_dir = ROOT / bin_dir
    meta_path = bin_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"No pre-tokenized data at {bin_dir}. Run `python prepare_data.py` first."
        )
    meta = json.loads(meta_path.read_text())

    # Refuse to train on token ids produced by a different tokenizer.
    if meta["vocab_size"] != tokenizer.get_vocab_size() or meta["eos_id"] != get_eos_id(
        tokenizer
    ):
        raise ValueError(
            f"{bin_dir} was built with vocab_size={meta['vocab_size']}, "
            f"eos_id={meta['eos_id']}, which doesn't match the current tokenizer. "
            "Re-run `python prepare_data.py --overwrite`."
        )
    if meta.get("tokenizer_sha256") and meta["tokenizer_sha256"] != file_sha256(
        tokenizer_path
    ):
        raise ValueError(
            f"Tokenizer file changed since {bin_dir} was built. "
            "Re-run `python prepare_data.py --overwrite`."
        )

    seq_len = cfg.model["max_seq_len"]
    train_ds = MemmapWindowDataset(bin_dir / "train.bin", seq_len)
    val_tokens = np.fromfile(bin_dir / "val.bin", dtype=np.uint16).astype(np.int64)
    print(
        f"Data: {train_ds.n_tokens:,} train tokens ({len(train_ds):,} windows) | "
        f"{len(val_tokens):,} val tokens from {meta.get('val_docs', 0):,} docs"
    )
    return train_ds, val_tokens


def build_local_data(cfg: TrainConfig, tokenizer) -> tuple[TokenChunkDataset, list[int]]:
    tcfg = cfg.training
    data_path = Path(cfg.data.get("local_path") or tcfg.get("data_path", "data/cleaned_corpus.txt"))
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {data_path}. "
            "Add your corpus file or switch data.source to 'hf'."
        )

    print(f"Tokenizing corpus: {data_path}")
    all_tokens = tokenize_corpus(data_path, tokenizer)
    train_tokens, val_tokens = split_token_stream(all_tokens, tcfg.get("val_split", 0.01))
    print(
        f"Tokens: {len(all_tokens):,} total | "
        f"{len(train_tokens):,} train | {len(val_tokens):,} val"
    )
    seq_len = cfg.model["max_seq_len"]
    return TokenChunkDataset(train_tokens, seq_len), val_tokens


def build_val_loader(
    val_tokens, seq_len: int, batch_size: int
) -> DataLoader | None:
    if len(val_tokens) <= seq_len:
        print(
            f"Validation split has only {len(val_tokens)} tokens "
            f"(need > {seq_len}); skipping val evaluation."
        )
        return None
    val_ds = TokenChunkDataset(val_tokens, seq_len)
    print(f"Validation chunks: {len(val_ds):,}")
    return DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)


def build_model(cfg: TrainConfig, vocab_size: int, device: torch.device) -> miniSLM:
    model = miniSLM(vocab_size=vocab_size, **cfg.model)
    return model.to(device)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def lr_at_step(
    step: int,
    base_lr: float,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return base_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tcfg: dict,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        with amp_context(device, tcfg)[0]:
            logits = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
        total_loss += loss.item()
        total_tokens += y.numel()

    model.train()
    return total_loss / max(total_tokens, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: TrainConfig,
    tokens_seen: int = 0,
    val_loss: float | None = None,
    best_val: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "model": cfg.model,
                "tokenizer": cfg.tokenizer,
            },
            "val_loss": val_loss,
            "best_val": best_val,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt


def push_checkpoint(cfg: TrainConfig, checkpoint_dir: Path) -> None:
    """Uploads latest.pt/best.pt to the Hugging Face repo in data.hf_push_repo."""
    repo = cfg.data.get("hf_push_repo")
    if not repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
        for name in ("latest.pt", "best.pt"):
            path = checkpoint_dir / name
            if path.exists():
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=f"checkpoints/{name}",
                    repo_id=repo,
                    repo_type="model",
                )
    except Exception as exc:  # noqa: BLE001
        print(f"Checkpoint upload to {repo} failed: {exc}")


def resolve_resume_path(tcfg: dict, checkpoint_dir: Path) -> Path | None:
    resume = tcfg.get("resume", "auto")
    if resume in (False, None, "false", "none", ""):
        return None
    if resume == "auto":
        candidate = checkpoint_dir / "latest.pt"
        return candidate if candidate.exists() else None
    candidate = Path(resume)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.exists():
        print(f"Resume checkpoint {candidate} not found; starting fresh.")
        return None
    return candidate


def train(config_path: str | Path = "config.yaml", on_checkpoint=None) -> None:
    cfg = load_config(config_path)
    tcfg = cfg.training
    set_seed(tcfg.get("seed", 42))
    device = get_device()
    print(f"Using device: {device}")
    torch.set_float32_matmul_precision("high")

    tokenizer_path = ROOT / cfg.tokenizer["path"]
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tokenizer_path}. "
            "Run tokenizer/train_tokenizer.py first."
        )

    tokenizer = load_tokenizer(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size < cfg.tokenizer.get("vocab_size", 0) * 0.5:
        print(
            f"WARNING: tokenizer vocab is only {vocab_size} tokens but config "
            f"expects ~{cfg.tokenizer.get('vocab_size')}. Did you train the "
            "tokenizer on the full corpus?"
        )

    seq_len = cfg.model["max_seq_len"]
    batch_size = int(tcfg["batch_size"])
    grad_accum = max(1, int(tcfg.get("grad_accum", 1)))
    max_steps = int(tcfg["max_steps"])
    tokens_per_step = batch_size * seq_len * grad_accum

    data_source = cfg.data.get("source", "bin")
    if data_source == "bin":
        train_ds, val_tokens = build_bin_data(cfg, tokenizer, tokenizer_path)
    elif data_source == "local":
        train_ds, val_tokens = build_local_data(cfg, tokenizer)
    else:
        raise ValueError(
            f"Unknown data.source {data_source!r}. Use 'bin' (run prepare_data.py "
            "first; this replaces the old 'hf' streaming mode) or 'local'."
        )

    val_loader = build_val_loader(val_tokens, seq_len, batch_size)
    pin = device.type == "cuda"
    sampler = None
    if isinstance(train_ds, MemmapWindowDataset):
        num_workers = int(tcfg.get("num_workers", 2))
        sampler = ResumableRandomSampler(len(train_ds), seed=int(cfg.data.get("seed", 42)))
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin,
            persistent_workers=num_workers > 0,
            prefetch_factor=4 if num_workers > 0 else None,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=pin,
        )

    model = build_model(cfg, vocab_size, device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(
        f"Steps: {max_steps:,} | tokens/step: {tokens_per_step:,} | "
        f"planned tokens: {max_steps * tokens_per_step:,}"
    )

    if tcfg.get("compile", False) and device.type == "cuda":
        print("Compiling model with torch.compile ...")
        model = torch.compile(model)

    weight_decay = float(tcfg.get("weight_decay", 0.1))
    decay_params, no_decay_params = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay_params if p.dim() >= 2 else no_decay_params).append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(tcfg["learning_rate"]),
        betas=tuple(tcfg.get("betas", (0.9, 0.95))),
        fused=device.type == "cuda",
    )

    _, amp_enabled, amp_dtype = amp_context(device, tcfg)
    scaler = torch.amp.GradScaler(
        device.type, enabled=amp_enabled and amp_dtype == torch.float16
    )
    print(
        f"Precision: {'fp32' if not amp_enabled else str(amp_dtype).split('.')[-1]}"
    )

    checkpoint_dir = ROOT / tcfg.get("checkpoint_dir", "checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.jsonl"

    def log_metrics(record: dict) -> None:
        record["time"] = time.time()
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def checkpoint_saved() -> None:
        if on_checkpoint is not None:
            on_checkpoint()

    step = 0
    tokens_seen = 0
    best_val = float("inf")

    resume_path = resolve_resume_path(tcfg, checkpoint_dir)
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model, optimizer, device)
        step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", step * tokens_per_step))
        best_val = float(ckpt.get("best_val", float("inf")))
        if sampler is not None:
            # Jump to the exact sample position; no data is re-read.
            sampler.start = tokens_seen // seq_len
        print(f"Resumed {resume_path.name} at step {step:,} ({tokens_seen:,} tokens)")

    if step >= max_steps:
        print("Checkpoint is already at max_steps. Nothing to do.")
        return

    use_wandb = tcfg.get("use_wandb", False)
    if use_wandb:
        import wandb

        wandb.init(
            project=tcfg.get("wandb_project", "mini-slm"),
            config=yaml.safe_load(open(config_path)),
        )

    log_metrics(
        {
            "type": "run_start",
            "step": step,
            "tokens": tokens_seen,
            "params": param_count,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
            "precision": str(amp_dtype).split(".")[-1] if amp_enabled else "fp32",
            "tokens_per_step": tokens_per_step,
            "max_steps": max_steps,
            "train_tokens_available": int(getattr(train_ds, "n_tokens", 0)),
            "val_tokens": int(len(val_tokens)),
            "config": {"model": cfg.model, "training": tcfg},
        }
    )

    model.train()
    running_loss = torch.zeros((), device=device)
    running_gnorm = torch.zeros((), device=device)
    log_interval = int(tcfg.get("log_interval", 10))
    eval_interval = int(tcfg.get("eval_interval", 0) or 0)
    save_interval = int(tcfg.get("save_interval", 0) or 0)
    warmup_steps = int(tcfg.get("warmup_steps", 0))
    base_lr = float(tcfg["learning_rate"])
    min_lr_ratio = float(tcfg.get("min_lr_ratio", 0.1))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    pbar = tqdm(total=max_steps, initial=step, desc="Training")

    loader_iter = iter(train_loader)

    def next_batch():
        nonlocal loader_iter
        try:
            return next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            return next(loader_iter)

    log_time = time.time()
    log_tokens = 0
    while step < max_steps:
        lr = lr_at_step(step, base_lr, warmup_steps, max_steps, min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        micro_loss = torch.zeros((), device=device)
        for _ in range(grad_accum):
            x, y = next_batch()
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with amp_context(device, tcfg)[0]:
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.reshape(-1),
                )

            (loss / grad_accum).backward()
            micro_loss += loss.detach().float()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip if grad_clip > 0 else float("inf")
        )
        running_gnorm += grad_norm.detach().float()
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        step += 1
        tokens_seen += tokens_per_step
        log_tokens += tokens_per_step
        running_loss += micro_loss / grad_accum
        pbar.update(1)

        if log_interval > 0 and step % log_interval == 0:
            avg_loss = running_loss.item() / log_interval
            avg_gnorm = running_gnorm.item() / log_interval
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")
            elapsed = max(time.time() - log_time, 1e-9)
            tok_per_sec = log_tokens / elapsed
            log_metrics(
                {
                    "type": "train",
                    "step": step,
                    "tokens": tokens_seen,
                    "loss": avg_loss,
                    "lr": lr,
                    "grad_norm": avg_gnorm,
                    "tok_per_sec": tok_per_sec,
                    "interval_s": elapsed,
                }
            )
            print(
                f"\nStep {step:,}: train_loss={avg_loss:.4f} lr={lr:.2e} "
                f"tokens={tokens_seen:,} tok/s={tok_per_sec:,.0f}"
            )
            if use_wandb:
                wandb.log(
                    {
                        "train/loss": avg_loss,
                        "train/lr": lr,
                        "train/tokens": tokens_seen,
                        "train/tokens_per_sec": tok_per_sec,
                    },
                    step=step,
                )
            running_loss.zero_()
            running_gnorm.zero_()
            log_tokens = 0
            log_time = time.time()

        if val_loader is not None and eval_interval > 0 and step % eval_interval == 0:
            val_loss = evaluate(model, val_loader, device, tcfg)
            print(f"\nStep {step:,}: val_loss={val_loss:.4f}")
            log_metrics(
                {
                    "type": "val",
                    "step": step,
                    "tokens": tokens_seen,
                    "loss": val_loss,
                    "ppl": math.exp(min(val_loss, 50.0)),
                }
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model,
                    optimizer,
                    step,
                    cfg,
                    tokens_seen,
                    val_loss,
                    best_val,
                )
                push_checkpoint(cfg, checkpoint_dir)
            checkpoint_saved()
            if use_wandb:
                wandb.log({"val/loss": val_loss}, step=step)
            log_time = time.time()

        if save_interval > 0 and step % save_interval == 0:
            save_checkpoint(
                checkpoint_dir / f"step_{step}.pt",
                model,
                optimizer,
                step,
                cfg,
                tokens_seen,
                None,
                best_val,
            )
            save_checkpoint(
                checkpoint_dir / "latest.pt",
                model,
                optimizer,
                step,
                cfg,
                tokens_seen,
                None,
                best_val,
            )
            push_checkpoint(cfg, checkpoint_dir)
            checkpoint_saved()
            print(f"\nSaved checkpoint at step {step:,}")
            log_time = time.time()

    pbar.close()

    final_val_loss = evaluate(model, val_loader, device, tcfg) if val_loader else None
    if final_val_loss is not None:
        log_metrics(
            {
                "type": "val",
                "step": step,
                "tokens": tokens_seen,
                "loss": final_val_loss,
                "ppl": math.exp(min(final_val_loss, 50.0)),
            }
        )
        if final_val_loss < best_val:
            best_val = final_val_loss
            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                step,
                cfg,
                tokens_seen,
                final_val_loss,
                best_val,
            )
    save_checkpoint(
        checkpoint_dir / "latest.pt",
        model,
        optimizer,
        step,
        cfg,
        tokens_seen,
        final_val_loss,
        best_val,
    )
    if final_val_loss is not None:
        print(f"Training complete. Final val_loss={final_val_loss:.4f}")
    else:
        print("Training complete.")

    push_checkpoint(cfg, checkpoint_dir)
    log_metrics({"type": "run_end", "step": step, "tokens": tokens_seen, "best_val": best_val})
    checkpoint_saved()
    print(f"Latest checkpoint: {checkpoint_dir / 'latest.pt'}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train miniSLM")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    train(args.config)