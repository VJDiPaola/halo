"""Modal jobs for Slate Audit on Halo's official 1.3.0 Blackwell image (`check`, `train_sft`, `eval_8gpu`)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "halo-slate-audit"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_PATH = Path("/mnt/halo")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir("halo", remote_path="/workspace/halo", ignore=["**/__pycache__"])
    .add_local_dir("scripts", remote_path="/workspace/scripts", ignore=["**/__pycache__"])
    .add_local_dir("jinja-templates", remote_path="/workspace/jinja-templates")
    .add_local_dir("slate_audit", remote_path="/workspace/slate_audit", ignore=["**/__pycache__"])
)


def _prepare_volume_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "eval"):
        (VOLUME_PATH / subdir).mkdir(parents=True, exist_ok=True)


@app.function(
    image=image,
    volumes={str(VOLUME_PATH): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def check() -> str:
    """Run ruff, pytest, and a real GPT-OSS Harmony completion-masking check inside the Halo 1.3.0 image."""
    _prepare_volume_dirs()
    os.chdir("/workspace")
    subprocess.run(["ruff", "check", "slate_audit"], check=True)
    subprocess.run(["pytest", "slate_audit", "-q"], check=True)

    probe_code = """
import json
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.turn_markers import resolve_eos_token_ids
from slate_audit.dataset import build_sft_row
from slate_audit.generator import generate

model_id = "unsloth/gpt-oss-20b-BF16"
tok = AutoTokenizer.from_pretrained(model_id)
tok.chat_template = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text(encoding="utf-8")
cfg = AutoConfig.from_pretrained(model_id)
gen_cfg = GenerationConfig.from_pretrained(model_id)
eos = resolve_eos_token_ids(tok, cfg, gen_cfg)
row = build_sft_row(generate("train", 0))
rendered = tok.apply_chat_template(row["messages"], tokenize=False)
ids = tok(rendered, add_special_tokens=False)["input_ids"]
collator = DataCollatorForCompletionOnlyLM("<|start|>assistant", tokenizer=tok, eos_token_ids=eos)
labels = collator([{"input_ids": ids}])["labels"][0].tolist()
trained_ids = [tok_id for tok_id, lab in zip(ids, labels) if lab != -100]
trained_text = tok.decode(trained_ids, skip_special_tokens=False)
assert "<|channel|>analysis<|message|>Step 1" in trained_text, trained_text[:200]
assert "<|channel|>final<|message|>{" in trained_text, trained_text[-200:]
assert trained_text.endswith("<|return|>"), trained_text[-80:]
print(json.dumps({"total_tokens": len(ids), "trained_tokens": len(trained_ids)}))
"""
    proc = subprocess.run(["python", "-c", probe_code], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    volume.commit()
    return proc.stdout.strip()


@app.function(
    image=image,
    gpu="B200:8",
    volumes={str(VOLUME_PATH): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=12 * 3600,
)
def train_sft(
    run_name: str = "gptoss-20b-sft",
    train_count: int = 2400,
    val_count: int = 200,
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    learning_rate: float = 1.0e-4,
) -> str:
    """Generate the verified SFT splits on the Modal Volume and run 8x B200 EP8 SFT."""
    _prepare_volume_dirs()
    os.chdir("/workspace")
    bundle_dir = VOLUME_PATH / "data" / f"sft-{train_count}-{val_count}"
    sft_dir = bundle_dir / "sft"
    if not (sft_dir / "train.jsonl").is_file():
        subprocess.run(
            [
                "python",
                "-m",
                "slate_audit.dataset",
                "--mode",
                "sft",
                "--output_dir",
                str(bundle_dir),
                "--train_count",
                str(train_count),
                "--val_count",
                str(val_count),
            ],
            check=True,
        )

    output_dir = VOLUME_PATH / "checkpoints" / run_name
    cmd = [
        "torchrun",
        "--nproc_per_node=8",
        "scripts/training/sft.py",
        "slate_audit/configs/gptoss_20b_sft.yaml",
        f"--dataset={sft_dir}",
        f"--output_dir={output_dir}",
        f"--num_train_epochs={num_train_epochs}",
        f"--learning_rate={learning_rate}",
        "--overwrite_output_dir=true",
        "--report_to=none",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
        cmd.append(f"--save_steps={max_steps}")
    subprocess.run(cmd, check=True)
    volume.commit()
    checkpoints = sorted(path.name for path in output_dir.glob("checkpoint-*"))
    return json.dumps({"output_dir": str(output_dir), "checkpoints": checkpoints})


@app.function(
    image=image,
    gpu="B200:8",
    volumes={str(VOLUME_PATH): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_8gpu(
    model: str = "unsloth/gpt-oss-20b-BF16",
    eval_data: str = "generate",
    splits: str = "test_id,test_term,test_ood",
    count: int = 100,
    seed: int = 0,
    temperature: float = 0.2,
    max_tokens: int = 24576,
    batch_size: int = 16,
    tag: str = "",
) -> str:
    """Run 8-GPU data-parallel evaluation inside the Halo Blackwell 1.3.0 image."""
    _prepare_volume_dirs()
    os.chdir("/workspace")
    out_dir = VOLUME_PATH / "eval"
    cmd = [
        "torchrun",
        "--nproc_per_node=8",
        "-m",
        "slate_audit.evaluate",
        f"--model={model}",
        f"--eval_data={eval_data}",
        f"--splits={splits}",
        f"--count={count}",
        f"--seed={seed}",
        f"--temperature={temperature}",
        f"--max_tokens={max_tokens}",
        f"--batch_size={batch_size}",
        f"--output_dir={out_dir}",
    ]
    if tag:
        cmd.append(f"--tag={tag}")
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    volume.commit()
    return result.stdout.strip()
