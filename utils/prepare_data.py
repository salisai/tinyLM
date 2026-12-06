"""
One-time tokenization of the pretraining corpus for tinyLM.

Reads the JSONL corpus in `data.hf_data_files` (a URL or local path, optionally
.zst), tokenizes every document once, and writes flat uint16 token files:

    <bin_dir>/train.bin   documents joined by <|endoftext|>
    <bin_dir>/val.bin     held-out documents, same format
    <bin_dir>/meta.json   token counts, vocab/eos ids, tokenizer hash

train.py then reads random 512-token windows from train.bin with np.memmap,
so training never touches the tokenizer and resuming is instant.

Validation documents are picked at random across the WHOLE file (each document
goes to val with probability `data.val_fraction`), not from the head, so val
covers every source even if the file is grouped by source.

If documents carry a field naming their source, set `data.source_field` and
this script prints where each source appears in the file, which tells you
whether the file is grouped by source.

Usage:
    python prepare_data.py                 # uses config.yaml
    python prepare_data.py --overwrite     # rebuild existing files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tokenizer"))

from tokenizer.train_tokenizer import load_tokenizer  # noqa: E402

EOS_TOKEN = "<|endoftext|>"
TOKEN_DTYPE = np.uint16


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


LICENSE_RE = re.compile(r"(?i)licen[sc]e|copyright|\(c\)")


def strip_license_header(text: str) -> str:
    lines = text.split("\n")
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith(("#", "//"))):
        i += 1
    if i and LICENSE_RE.search("\n".join(lines[:i])):
        text = "\n".join(lines[i:])
    stripped = text.lstrip()
    for quote in ('"""', "'''"):
        if stripped.startswith(quote):
            end = stripped.find(quote, 3)
            if end != -1 and LICENSE_RE.search(stripped[: end + 3]):
                return stripped[end + 3 :].lstrip("\n")
    return text


def clean_doc(text: str, category: str | None, max_chars: int, stats: dict) -> str | None:
    if max_chars and len(text) > max_chars:
        stats["too_long"] += 1
        return None
    head = text[:20000]
    if len(head) > 2000:
        raw = head.encode("utf-8")
        if len(zlib.compress(raw)) / len(raw) < 0.12:
            stats["repetitive"] += 1
            return None
    sample = text[:5000]
    if sample and sum(ord(ch) > 127 for ch in sample) / len(sample) > 0.3:
        stats["non_ascii"] += 1
        return None
    if category == "code":
        new = strip_license_header(text)
        if new != text:
            stats["license_stripped"] += 1
            text = new
        if not text.strip():
            stats["empty_after_clean"] += 1
            return None
    return text


def iter_docs(dcfg: dict):
    from datasets import load_dataset

    ds = load_dataset(
        "json",
        data_files=dcfg["hf_data_files"],
        split=dcfg.get("hf_split", "train"),
        streaming=True,
    )
    yield from ds


def report_sources(source_stats: dict, total_docs: int, val_sources: dict) -> None:
    if not source_stats:
        return
    print("\nSource layout in the file (doc index of first/last appearance):")
    print(f"  {'source':<24}{'docs':>12}{'first':>12}{'last':>12}{'val docs':>10}")
    for name, (first, last, count) in sorted(source_stats.items(), key=lambda kv: kv[1][0]):
        print(
            f"  {str(name)[:23]:<24}{count:>12,}{first:>12,}{last:>12,}"
            f"{val_sources.get(name, 0):>10,}"
        )
    # A source is "spread" if it shows up across most of the file.
    spans = [(last - first + 1) / max(total_docs, 1) for first, last, _ in source_stats.values()]
    if len(source_stats) > 1 and max(spans) < 0.9:
        print(
            "  -> Sources occupy separate stretches of the file: it IS grouped by "
            "source.\n     That's fine now: train.py samples windows from the whole "
            "file and val is drawn file-wide."
        )
    else:
        print("  -> Sources are interleaved across the file.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize the miniSLM corpus")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    dcfg = cfg.get("data", {})

    out_dir = Path(dcfg.get("bin_dir", "data/tokenized"))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not args.overwrite:
        print(f"{meta_path} already exists. Pass --overwrite to rebuild.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = ROOT / cfg["tokenizer"]["path"]
    tokenizer = load_tokenizer(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
        raise ValueError(f"vocab_size {vocab_size} does not fit in uint16")
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise ValueError(f"Tokenizer has no {EOS_TOKEN} token")

    text_field = dcfg.get("text_field", "text")
    source_field = dcfg.get("source_field")
    min_chars = int(dcfg.get("min_doc_chars", 0) or 0)
    max_docs = dcfg.get("max_docs")
    max_docs = int(max_docs) if max_docs is not None else None
    val_fraction = float(dcfg.get("val_fraction", 0.0005))
    clean = bool(dcfg.get("clean", True))
    max_chars = int(dcfg.get("max_doc_chars", 100_000) or 0)
    category_field = dcfg.get("category_field", "category")
    clean_stats = {"too_long": 0, "repetitive": 0, "non_ascii": 0, "license_stripped": 0, "empty_after_clean": 0}
    seed = int(dcfg.get("seed", 42))
    batch_docs = int(dcfg.get("tokenize_batch_docs", 1024))
    rng = random.Random(seed)

    paths = {s: out_dir / f"{s}.bin" for s in ("train", "val")}
    tmp_paths = {s: p.with_suffix(".bin.tmp") for s, p in paths.items()}
    files = {s: open(p, "wb") for s, p in tmp_paths.items()}
    n_tokens = {"train": 0, "val": 0}
    n_docs = {"train": 0, "val": 0}
    source_stats: dict = {}  # source -> [first_idx, last_idx, count]
    val_sources: dict = {}

    pending_texts: list[str] = []
    pending_splits: list[str] = []

    def flush() -> None:
        if not pending_texts:
            return
        # encode_batch tokenizes in parallel across CPU cores (Rust side).
        for enc, split in zip(tokenizer.encode_batch(pending_texts), pending_splits):
            ids = np.fromiter(enc.ids, dtype=TOKEN_DTYPE, count=len(enc.ids))
            files[split].write(ids.tobytes())
            files[split].write(np.array([eos_id], dtype=TOKEN_DTYPE).tobytes())
            n_tokens[split] += len(ids) + 1
            n_docs[split] += 1
        pending_texts.clear()
        pending_splits.clear()

    print(f"Tokenizing {dcfg['hf_data_files']}")
    start = time.time()
    total_docs = 0
    pbar = tqdm(unit="doc", smoothing=0.05)
    try:
        for i, doc in enumerate(iter_docs(dcfg)):
            if max_docs is not None and i >= max_docs:
                break
            total_docs = i + 1
            pbar.update(1)

            if source_field:
                name = doc.get(source_field)
                st = source_stats.setdefault(name, [i, i, 0])
                st[1] = i
                st[2] += 1

            text = doc.get(text_field)
            if not text or len(text) < min_chars:
                continue
            if clean:
                text = clean_doc(text, doc.get(category_field), max_chars, clean_stats)
                if text is None:
                    continue

            split = "val" if rng.random() < val_fraction else "train"
            if split == "val" and source_field:
                name = doc.get(source_field)
                val_sources[name] = val_sources.get(name, 0) + 1
            pending_texts.append(text)
            pending_splits.append(split)

            if len(pending_texts) >= batch_docs:
                flush()
                pbar.set_postfix(tokens=f"{n_tokens['train'] + n_tokens['val']:,}")
        flush()
    finally:
        pbar.close()
        for f in files.values():
            f.close()

    for s in ("train", "val"):
        tmp_paths[s].replace(paths[s])

    meta = {
        "dtype": "uint16",
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "tokenizer_path": cfg["tokenizer"]["path"],
        "tokenizer_sha256": file_sha256(tokenizer_path),
        "source_files": dcfg["hf_data_files"],
        "val_fraction": val_fraction,
        "seed": seed,
        "min_doc_chars": min_chars,
        "max_docs": max_docs,
        "clean": clean,
        "clean_stats": clean_stats,
        "docs_read": total_docs,
        "train_docs": n_docs["train"],
        "val_docs": n_docs["val"],
        "train_tokens": n_tokens["train"],
        "val_tokens": n_tokens["val"],
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    elapsed = time.time() - start
    total = n_tokens["train"] + n_tokens["val"]
    print(
        f"\nDone in {elapsed / 60:.1f} min ({total / max(elapsed, 1e-9):,.0f} tok/s)\n"
        f"  train: {n_tokens['train']:,} tokens from {n_docs['train']:,} docs "
        f"({paths['train'].stat().st_size / 1e9:.2f} GB)\n"
        f"  val:   {n_tokens['val']:,} tokens from {n_docs['val']:,} docs\n"
        f"  cleaning: {clean_stats}"
    )
    seq_len = int(cfg["model"]["max_seq_len"])
    if n_tokens["val"] <= seq_len:
        print(f"  WARNING: val has <= {seq_len} tokens; raise data.val_fraction.")
    report_sources(source_stats, total_docs, val_sources)


if __name__ == "__main__":
    main()