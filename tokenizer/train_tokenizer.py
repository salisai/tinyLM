"""
BPE tokenizer training for miniSLM.

The committed `domain_tokenizer.json` may have been trained on a small local
sample. Before pretraining, retrain it on the real corpus, ideally streaming
straight from Hugging Face:

    python tokenizer/train_tokenizer.py --source hf --max-docs 200000
    python tokenizer/train_tokenizer.py --source local --files data/cleaned_corpus.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

DEFAULT_HF_URL = (
    "https://huggingface.co/datasets/salisai/slm-pretrain-corpus/resolve/main/"
    "final_corpus.jsonl.zst"
)
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


def build_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def build_trainer(
    vocab_size: int = 16000,
    min_frequency: int = 2,
) -> trainers.BpeTrainer:
    return trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )


def train_tokenizer(
    files: list[str],
    vocab_size: int = 16000,
    save_path: str = "tokenizer/domain_tokenizer.json",
    min_frequency: int = 2,
):
    tokenizer = build_tokenizer()
    trainer = build_trainer(vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer.train(files, trainer)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    print(f"Saved tokenizer to {save_path} with vocab size {vocab_size}.")
    return tokenizer


def iter_hf_texts(
    url: str = DEFAULT_HF_URL,
    text_field: str = "text",
    max_docs: int | None = 200000,
    shuffle_buffer: int = 10000,
    seed: int = 42,
):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=url, split="train", streaming=True)
    if shuffle_buffer and shuffle_buffer > 0:
        ds = ds.shuffle(buffer_size=shuffle_buffer, seed=seed)
    for i, doc in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break
        text = doc.get(text_field)
        if text:
            yield text


def train_tokenizer_from_iterator(
    texts,
    vocab_size: int = 16000,
    save_path: str = "tokenizer/domain_tokenizer.json",
    min_frequency: int = 2,
):
    tokenizer = build_tokenizer()
    trainer = build_trainer(vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    print(f"Saved tokenizer to {save_path} with vocab size {vocab_size}.")
    return tokenizer


def load_tokenizer(path: str = "tokenizer/domain_tokenizer.json") -> Tokenizer:
    return Tokenizer.from_file(path)


def run_diagnostics(tokenizer: Tokenizer, sample_texts: list[str]):
    """
    Compression ratio, fragmentation, round-trip, and vocab size. Run this
    immediately after training, before you trust the tokenizer.
    """
    total_chars, total_tokens = 0, 0
    for text in sample_texts:
        enc = tokenizer.encode(text)
        total_chars += len(text)
        total_tokens += len(enc.ids)
    ratio = total_chars / total_tokens if total_tokens else 0

    print(f" Compression ratio: {ratio:.2f} chars/token")
    if ratio < 3:
        print("    -> WARNING: low ratio, vocab may be too fragmented for this domain")
    elif ratio > 6:
        print("    -> WARNING: unusually high ratio, check for repeated boilerplate")
    else:
        print("    -> looks healthy")

    print("\n Common word fragmentation:")
    for w in ["the", "and", "model", "language", "transformer", "def", "int"]:
        toks = tokenizer.encode(w).tokens
        print(f"    {w!r:15s} -> {toks}")

    print("\n Round-trip correctness:")
    all_pass = True
    for text in sample_texts:
        ids = tokenizer.encode(text).ids
        decoded = tokenizer.decode(ids)
        ok = decoded == text
        all_pass = all_pass and ok
        if not ok:
            print(f"    MISMATCH:\n      original: {text!r}\n      decoded:  {decoded!r}")

    print(f"    All samples round-trip correctly: {all_pass}")
    print(f"\n Vocab size: {tokenizer.get_vocab_size()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the miniSLM BPE tokenizer")
    parser.add_argument("--source", choices=["hf", "local"], default="hf")
    parser.add_argument("--url", default=DEFAULT_HF_URL, help="Hugging Face JSONL(.zst) URL")
    parser.add_argument("--files", nargs="*", default=["data/cleaned_corpus.txt"])
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--max-docs", type=int, default=200000)
    parser.add_argument("--shuffle-buffer", type=int, default=10000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--output", default="tokenizer/domain_tokenizer.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.source == "hf":
        texts = iter_hf_texts(
            url=args.url,
            max_docs=args.max_docs,
            shuffle_buffer=args.shuffle_buffer,
        )
        tok = train_tokenizer_from_iterator(
            texts,
            vocab_size=args.vocab_size,
            save_path=args.output,
            min_frequency=args.min_frequency,
        )
    else:
        tok = train_tokenizer(
            files=args.files,
            vocab_size=args.vocab_size,
            save_path=args.output,
            min_frequency=args.min_frequency,
        )

    samples = [
        "The quick brown fox jumps over the lazy dog.",
        "def add(a, b):\n    return a + b",
        "The derivative of x^2 is 2x, so the gradient is positive.",
    ]
    run_diagnostics(tok, samples)
