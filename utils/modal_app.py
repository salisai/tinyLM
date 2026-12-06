"""
Runs the whole tinyLM pipeline on Modal.

Everything persistent lives on the Modal volume "tinylm-vol":
    /vol/raw/                 downloaded corpus (.jsonl.zst)
    /vol/data/tokenized/      train.bin, val.bin, meta.json
    /vol/checkpoints/         best.pt, latest.pt, step_*.pt, metrics.jsonl
    /vol/reports/             plots, summary.json, samples.md, results.md
A smoke run uses the same layout under /vol/smoke/.

Commands, in order:
    modal run modal_app.py::prepare --smoke          # 2-3 min sanity check (optional)
    modal run modal_app.py::train --smoke            # 60-step GPU sanity check (optional)
    modal run modal_app.py::prepare                  # download + clean + tokenize the corpus
    modal run --detach modal_app.py::train           # full training on an A10G, then report
    modal run modal_app.py::download                 # copy graphs + metrics to ./assets
    modal run modal_app.py::upload --repo-id <user>/tinyLM   # push the model to Hugging Face

Re-running train resumes from /vol/checkpoints/latest.pt.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE = "/root/tinyLM"
VOL = "/vol"

app = modal.App("tinylm")
volume = modal.Volume.from_name("tinylm-vol", create_if_missing=True)
hf_secret = modal.Secret.from_dotenv(__file__)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .pip_install(
        "torch==2.12.1",
        "numpy==2.4.6",
        "pyyaml==6.0.3",
        "tokenizers==0.23.1",
        "datasets==5.0.0",
        "tqdm==4.68.3",
        "zstandard==0.25.0",
        "huggingface_hub==1.20.1",
        "safetensors",
        "matplotlib",
    )
    .env({"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "true"})
    .add_local_dir(
        ROOT,
        REMOTE,
        ignore=[
            ".venv", ".venv/**", ".git", ".git/**", "data", "data/**", "checkpoints", "checkpoints/**",
            "reports", "reports/**", "assets", "assets/**", "**/__pycache__/**", ".env", "**/*.pt",
        ],
    )
)


def base_dir(smoke: bool) -> str:
    return f"{VOL}/smoke" if smoke else VOL


def paths(smoke: bool) -> dict[str, str]:
    base = base_dir(smoke)
    return {
        "bin_dir": f"{base}/data/tokenized",
        "checkpoint_dir": f"{base}/checkpoints",
        "report_dir": f"{base}/reports",
    }


def setup_remote() -> None:
    os.chdir(REMOTE)
    for p in (REMOTE, f"{REMOTE}/model", f"{REMOTE}/tokenizer"):
        if p not in sys.path:
            sys.path.insert(0, p)


def write_config(smoke: bool, overrides: dict | None = None) -> tuple[str, dict]:
    import yaml

    with open(f"{REMOTE}/config.yaml") as f:
        cfg = yaml.safe_load(f)
    p = paths(smoke)
    cfg["data"]["bin_dir"] = p["bin_dir"]
    cfg["training"]["checkpoint_dir"] = p["checkpoint_dir"]
    cfg["training"]["num_workers"] = 4
    cfg["data"]["hf_push_repo"] = None
    if smoke:
        cfg["data"]["max_docs"] = 5000
        cfg["data"]["val_fraction"] = 0.02
        cfg["training"].update(
            max_steps=60, warmup_steps=10, eval_interval=20, save_interval=30, log_interval=5
        )
    for section, values in (overrides or {}).items():
        cfg[section].update(values)
    path = "/tmp/config.modal.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path, cfg


def download_corpus(url: str) -> str:
    import re

    from huggingface_hub import hf_hub_download

    m = re.search(r"huggingface\.co/datasets/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", url)
    if not m:
        return url
    repo_id, revision, filename = m.groups()
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="dataset",
        local_dir=f"{VOL}/raw",
    )
    volume.commit()
    return local


@app.function(image=image, volumes={VOL: volume}, cpu=8.0, memory=16384, timeout=4 * 3600)
def prepare(smoke: bool = False, overwrite: bool = False) -> None:
    setup_remote()
    _, cfg = write_config(smoke)
    local_file = download_corpus(cfg["data"]["hf_data_files"])
    print(f"Corpus file: {local_file} ({Path(local_file).stat().st_size / 1e9:.2f} GB)")
    cfg_path, _ = write_config(smoke, {"data": {"hf_data_files": local_file}})

    import prepare_data

    sys.argv = ["prepare_data.py", "--config", cfg_path] + (["--overwrite"] if overwrite else [])
    prepare_data.main()
    volume.commit()


def run_report(smoke: bool) -> None:
    import report

    p = paths(smoke)
    report.build_report(p["checkpoint_dir"], p["bin_dir"], p["report_dir"])
    volume.commit()


@app.function(
    image=image,
    gpu="A10G",
    volumes={VOL: volume},
    secrets=[hf_secret],
    cpu=8.0,
    memory=32768,
    timeout=24 * 3600,
)
def train(smoke: bool = False, fresh: bool = False) -> None:
    import time

    setup_remote()
    p = paths(smoke)
    if not Path(p["bin_dir"], "meta.json").exists():
        raise RuntimeError(
            f"No tokenized data in {p['bin_dir']}. Run: modal run modal_app.py::prepare"
            + (" --smoke" if smoke else "")
        )
    ckpt_dir = Path(p["checkpoint_dir"])
    if fresh and ckpt_dir.exists():
        archived = ckpt_dir.with_name(f"checkpoints_old_{int(time.time())}")
        ckpt_dir.rename(archived)
        print(f"Moved previous checkpoints to {archived}")
        volume.commit()
    cfg_path, _ = write_config(smoke)

    import train as trainer

    trainer.train(cfg_path, on_checkpoint=volume.commit)
    volume.commit()
    run_report(smoke)


@app.function(image=image, gpu="A10G", volumes={VOL: volume}, timeout=3600)
def report(smoke: bool = False) -> None:
    setup_remote()
    volume.reload()
    run_report(smoke)


@app.function(image=image, volumes={VOL: volume}, timeout=600)
def fetch_reports(smoke: bool = False) -> dict[str, bytes]:
    volume.reload()
    report_dir = Path(paths(smoke)["report_dir"])
    if not report_dir.exists():
        raise RuntimeError(f"No report at {report_dir}. Training (or modal_app.py::report) creates it.")
    return {
        str(f.relative_to(report_dir)).replace("\\", "/"): f.read_bytes()
        for f in report_dir.rglob("*")
        if f.is_file()
    }


@app.local_entrypoint()
def download(smoke: bool = False, out: str = "assets") -> None:
    files = fetch_reports.remote(smoke)
    out_dir = ROOT / out
    for rel, data in files.items():
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"  {dest.relative_to(ROOT)}")
    print(f"Downloaded {len(files)} files to {out_dir}")


@app.function(image=image, volumes={VOL: volume}, secrets=[hf_secret], timeout=3600)
def upload(repo_id: str = "", public: bool = False, include_checkpoint: bool = False, smoke: bool = False) -> str:
    setup_remote()
    volume.reload()
    from huggingface_hub import HfApi

    import hf_upload

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing. Add HF_TOKEN=<write token> to .env next to modal_app.py.")
    if not repo_id:
        repo_id = f"{HfApi(token=token).whoami()['name']}/tinyLM"
    _, cfg = write_config(smoke)
    p = paths(smoke)
    return hf_upload.upload(
        repo_id,
        p["checkpoint_dir"],
        p["report_dir"],
        private=not public,
        include_checkpoint=include_checkpoint,
        dataset_url=cfg["data"].get("hf_data_files"),
        token=token,
    )
