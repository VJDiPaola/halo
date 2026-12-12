"""Modal jobs for Slate Audit on Halo's images: `check`, `train_sft`, `publish_checkpoint`, `eval_1gpu`,
`eval_8gpu` and `eval_served`.

Run from the root of the checkout, which is mounted over the image's own Halo as `whitehalo launch` mounts it:

    python -m modal run slate_audit/modal_app.py::check
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_PATH = Path("/mnt/halo")
RECIPE = Path("slate_audit/configs/gptoss_20b_sft.yaml")

app = modal.App("halo-slate-audit")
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

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
serve_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace"})
    .add_local_dir("jinja-templates", remote_path="/workspace/jinja-templates")
    .add_local_dir("slate_audit", remote_path="/workspace/slate_audit", ignore=["**/__pycache__"])
)

_FUNCTION = {
    "image": image,
    "volumes": {str(VOLUME_PATH): volume},
    "secrets": [modal.Secret.from_name("huggingface-secret")],
}

_SERVE_FUNCTION = {
    **_FUNCTION,
    "image": serve_image,
}

_MASKING_PROBE = """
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
eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(model_id), GenerationConfig.from_pretrained(model_id))
row = build_sft_row(generate("train", 0))
ids = tok(tok.apply_chat_template(row["messages"], tokenize=False), add_special_tokens=False)["input_ids"]
collator = DataCollatorForCompletionOnlyLM("<|start|>assistant", tokenizer=tok, eos_token_ids=eos)
labels = collator([{"input_ids": ids}])["labels"][0].tolist()
trained = tok.decode([t for t, label in zip(ids, labels) if label != -100], skip_special_tokens=False)
assert "<|start|>assistant<|channel|>analysis<|message|>Step 1" in trained, trained[:200]
assert "<|end|><|start|>assistant<|channel|>final<|message|>{" in trained, trained[-300:]
assert trained.endswith("<|return|>"), trained[-80:]
assert "<|start|>user" not in trained
print(json.dumps({"total_tokens": len(ids), "trained_tokens": sum(label != -100 for label in labels)}))
"""


def _report(result: str) -> str:
    """`modal run` prints no return value, so a job's result goes to its log as well."""
    sys.stdout.write(f"RESULT {result}\n")
    return result


def _enter_workspace() -> None:
    for subdir in ("hf/datasets", "tmp", "data", "checkpoints", "eval"):
        (VOLUME_PATH / subdir).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


@app.function(**_FUNCTION, timeout=1800)
def check() -> str:
    """ruff, the tests, and which tokens of a real row the completion collator trains, inside the image."""
    _enter_workspace()
    subprocess.run(["ruff", "check", "slate_audit"], check=True)
    subprocess.run(["pytest", "slate_audit", "-q"], check=True)
    probe = subprocess.run(["python", "-c", _MASKING_PROBE], capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        raise RuntimeError(f"the masking probe failed:\n{probe.stdout[-2000:]}\n{probe.stderr[-6000:]}")
    return _report(probe.stdout.strip().splitlines()[-1])


@app.function(**_FUNCTION, gpu="B200:8", cpu=32, memory=262144, timeout=6 * 3600)
def train_sft(
    run_name: str = "gptoss-20b-sft",
    train_count: int = 9600,
    val_count: int = 200,
    max_steps: int = 0,
    num_train_epochs: float = 1.0,
    learning_rate: float = 1.0e-4,
    test_size: float = 0.02,
) -> str:
    """Writes the SFT rows to the Volume and trains the recipe on them at EP=8. `max_steps` above 0 is a smoke
    run that saves at its last step."""
    _enter_workspace()
    # Written again on every run, so the rows always come from the mounted generator.
    data_dir = VOLUME_PATH / "data" / run_name
    subprocess.run(
        [
            *("python", "-m", "slate_audit.dataset", "--mode=sft", f"--output_dir={data_dir}"),
            *(f"--train_count={train_count}", f"--val_count={val_count}"),
        ],
        check=True,
    )
    train_file = data_dir / "sft" / "train.jsonl"
    # `dataset` cannot be overridden on the command line, so the run takes a copy of the recipe that names the file.
    recipe = RECIPE.read_text(encoding="utf-8")
    hub_line = next(line for line in recipe.splitlines() if line.startswith("dataset:"))
    config = VOLUME_PATH / "tmp" / f"{run_name}.yaml"
    config.write_text(recipe.replace(hub_line, f"dataset: {train_file}"), encoding="utf-8")

    output_dir = VOLUME_PATH / "checkpoints" / run_name
    command = [
        *("torchrun", "--nproc_per_node=8", "scripts/training/sft.py", str(config)),
        *(f"--output_dir={output_dir}", "--overwrite_output_dir=true", f"--test_size={test_size}"),
        *(f"--num_train_epochs={num_train_epochs}", f"--learning_rate={learning_rate}"),
    ]
    if max_steps > 0:
        command += [f"--max_steps={max_steps}", "--save_strategy=steps", f"--save_steps={max_steps}", "--eval_steps=5"]
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()
    checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rpartition("-")[2]))
    last = checkpoints[-1] if checkpoints else None
    return _report(
        json.dumps(
            {
                "checkpoints": [str(path) for path in checkpoints],
                "last_checkpoint_files": sorted(path.name for path in last.iterdir()) if last else [],
            }
        )
    )


@app.function(**_FUNCTION, cpu=8, memory=32768, timeout=3 * 3600)
def publish_checkpoint(checkpoint: str, repo_id: str, private: bool = True) -> str:
    """Uploads a checkpoint directory on the Volume to a HuggingFace model repository, without the trainer's
    placeholder README and its scheduler state."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    volume.reload()
    folder = Path(checkpoint)
    if not folder.is_dir() or not (folder / "config.json").is_file():
        raise ValueError(f"checkpoint directory with config.json not found: {checkpoint}")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=checkpoint,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {folder.name}",
        ignore_patterns=["README.md", "scheduler.pt"],
    )
    files = sorted(
        (sibling.rfilename, sibling.size) for sibling in api.model_info(repo_id, files_metadata=True).siblings
    )
    return _report(json.dumps({"repo_id": repo_id, "private": private, "files": files}))


def _run_eval(
    model: str,
    splits: str,
    count: int,
    seed: int,
    temperature: float,
    max_tokens: int,
    batch_size: int,
    tag: str,
    extra_args: str,
) -> str:
    _enter_workspace()
    volume.reload()
    out_dir = VOLUME_PATH / "eval"
    command = [
        *("python", "-m", "slate_audit.evaluate", f"--model={model}", f"--splits={splits}", f"--count={count}"),
        *(f"--seed={seed}", f"--temperature={temperature}", f"--max_tokens={max_tokens}"),
        *(f"--batch_size={batch_size}", f"--output_dir={out_dir}", f"--tag={tag}"),
        *extra_args.split(),
    ]
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()
    stem = f"{model.strip('/').replace('/', '__').replace(':', '_')}-seed{seed}{tag}"
    return _report((out_dir / f"{stem}.summary.json").read_text(encoding="utf-8"))


_EVAL_DEFAULTS = {
    "model": "unsloth/gpt-oss-20b-BF16",
    "splits": "test_id,test_term,test_ood",
    "count": 100,
    "seed": 0,
    "temperature": 0.2,
    "max_tokens": 16384,
    "batch_size": 16,
    "tag": "",
    "extra_args": "",
}


@app.function(**_FUNCTION, gpu="B200", cpu=8, memory=98304, timeout=3 * 3600)
def eval_1gpu(
    model: str = _EVAL_DEFAULTS["model"],
    splits: str = _EVAL_DEFAULTS["splits"],
    count: int = _EVAL_DEFAULTS["count"],
    seed: int = _EVAL_DEFAULTS["seed"],
    temperature: float = _EVAL_DEFAULTS["temperature"],
    max_tokens: int = _EVAL_DEFAULTS["max_tokens"],
    batch_size: int = _EVAL_DEFAULTS["batch_size"],
    tag: str = _EVAL_DEFAULTS["tag"],
    extra_args: str = _EVAL_DEFAULTS["extra_args"],
) -> str:
    """The evaluation on one B200; `model` is a Hub id or a checkpoint directory on the Volume."""
    return _run_eval(model, splits, count, seed, temperature, max_tokens, batch_size, tag, extra_args)


@app.function(**_SERVE_FUNCTION, gpu="B200", cpu=16, memory=131072, timeout=6 * 3600)
def eval_served(
    model: str = _EVAL_DEFAULTS["model"],
    splits: str = _EVAL_DEFAULTS["splits"],
    count: int = _EVAL_DEFAULTS["count"],
    offset: int = 0,
    seeds: str = "0",
    temperature: float = _EVAL_DEFAULTS["temperature"],
    max_tokens: int = _EVAL_DEFAULTS["max_tokens"],
    max_workers: int = 96,
    max_model_len: int = 65536,
    request_timeout: float = 3600,
    tag: str = "-served",
) -> str:
    """Serves `model` with vLLM on one B200 and scores it through the OpenAI-compatible endpoint."""
    volume.reload()
    _enter_workspace()
    from slate_audit.evaluate import served_model  # noqa: PLC0415

    out_dir = VOLUME_PATH / "eval"
    summaries = []
    try:
        with served_model(
            model,
            chat_template="/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            max_model_len=max_model_len,
        ) as base_url:
            for seed_text in (part.strip() for part in seeds.split(",") if part.strip()):
                seed = int(seed_text)
                command = [
                    *("python", "-m", "slate_audit.evaluate", f"--model={model}"),
                    *(f"--base_url={base_url}", "--raw_harmony", f"--splits={splits}"),
                    *(f"--count={count}", f"--offset={offset}", f"--seed={seed}", f"--temperature={temperature}"),
                    *(f"--max_tokens={max_tokens}", f"--max_workers={max_workers}", f"--timeout={request_timeout}"),
                    *(f"--output_dir={out_dir}", f"--tag={tag}"),
                ]
                subprocess.run(command, cwd="/workspace", check=True)
                stem = f"{model.strip('/').replace('/', '__').replace(':', '_')}-seed{seed}{tag}"
                summaries.append(json.loads((out_dir / f"{stem}.summary.json").read_text(encoding="utf-8")))
    finally:
        volume.commit()
    return _report(json.dumps(summaries))


@app.function(**_FUNCTION, gpu="B200:8", cpu=32, memory=262144, timeout=6 * 3600)
def eval_8gpu(
    model: str = _EVAL_DEFAULTS["model"],
    splits: str = _EVAL_DEFAULTS["splits"],
    count: int = _EVAL_DEFAULTS["count"],
    seed: int = _EVAL_DEFAULTS["seed"],
    temperature: float = _EVAL_DEFAULTS["temperature"],
    max_tokens: int = _EVAL_DEFAULTS["max_tokens"],
    batch_size: int = _EVAL_DEFAULTS["batch_size"],
    tag: str = _EVAL_DEFAULTS["tag"],
    extra_args: str = _EVAL_DEFAULTS["extra_args"],
) -> str:
    """The evaluation on eight B200s, one copy of the model on each."""
    return _run_eval(model, splits, count, seed, temperature, max_tokens, batch_size, tag, extra_args)
