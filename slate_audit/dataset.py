"""Build verified SFT and evaluation JSONL splits from seeded policy-audit scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slate_audit.derivation import derive_audit
from slate_audit.generator import generate
from slate_audit.prompts import reference_answer, render_prompt
from slate_audit.scoring import score_text

EVAL_SPLITS = ("test_id", "test_term", "test_ood")


def build_sft_row(scenario: Any) -> dict[str, Any]:
    """One Halo SFT row carrying the Harmony `thinking` derivation and verified final JSON `content`.

    Both messages carry the same keys, so every `datasets` version types the column as one struct.
    """
    derived = derive_audit(scenario)
    content = json.dumps(derived.answer)
    score = score_text(scenario, content)
    if not score.parsed or abs(score.total - 1.0) > 1e-9:
        raise RuntimeError(f"SFT row {scenario.scenario_id} failed self-verification: {score}")
    return {
        "scenario_id": scenario.scenario_id,
        "split": scenario.split,
        "domain_id": scenario.domain_id,
        "term_ids": list(scenario.term_ids),
        "messages": [
            {"role": "user", "thinking": None, "content": render_prompt(scenario)},
            {"role": "assistant", "thinking": derived.thinking, "content": content},
        ],
    }


def build_eval_row(scenario: Any) -> dict[str, Any]:
    """One held-out evaluation row with serialized `Scenario` payload for lossless scoring."""
    ref = json.dumps(reference_answer(scenario))
    score = score_text(scenario, ref)
    if not score.parsed or abs(score.total - 1.0) > 1e-9:
        raise RuntimeError(f"eval row {scenario.scenario_id} failed self-verification: {score}")
    return {
        "scenario_id": scenario.scenario_id,
        "split": scenario.split,
        "domain_id": scenario.domain_id,
        "term_ids": list(scenario.term_ids),
        "prompt": render_prompt(scenario),
        "reference_answer": ref,
        "scenario": json.dumps(scenario.to_dict(), sort_keys=True),
    }


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def write_sft_splits(
    output_dir: Path, train_count: int = 2400, val_count: int = 200, offset: int = 0
) -> dict[str, Any]:
    """Write `train.jsonl` and `validation.jsonl` under `output_dir`, refusing duplicate prompts."""
    train_rows = [build_sft_row(generate("train", offset + index)) for index in range(train_count)]
    val_rows = [build_sft_row(generate("val", offset + index)) for index in range(val_count)]
    prompts = [row["messages"][0]["content"] for row in (*train_rows, *val_rows)]
    if len(set(prompts)) != len(prompts):
        raise RuntimeError("duplicate prompt detected inside SFT splits")
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "validation.jsonl", val_rows)
    return {"sft_dir": str(output_dir), "train": len(train_rows), "validation": len(val_rows)}


def write_eval_splits(
    output_dir: Path, count_per_split: int = 100, splits: Sequence[str] = EVAL_SPLITS, offset: int = 0
) -> dict[str, Any]:
    """Write one JSONL file per held-out split under `output_dir`, refusing duplicate prompts."""
    counts: dict[str, int] = {}
    prompts: list[str] = []
    for split in splits:
        rows = [build_eval_row(generate(split, offset + index)) for index in range(count_per_split)]
        prompts.extend(row["prompt"] for row in rows)
        _write_jsonl(output_dir / f"{split}.jsonl", rows)
        counts[split] = len(rows)
    if len(set(prompts)) != len(prompts):
        raise RuntimeError("duplicate prompt detected inside evaluation splits")
    return {"eval_dir": str(output_dir), "splits": counts}


def verify_no_overlap(sft_dir: Path, eval_dir: Path) -> None:
    """Raise when any scenario ID or rendered prompt appears in both `sft_dir` and `eval_dir`."""
    sft_ids: set[str] = set()
    sft_prompts: set[str] = set()
    for path in sorted(sft_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sft_ids.add(row["scenario_id"])
            sft_prompts.add(row["messages"][0]["content"])
    for path in sorted(eval_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["scenario_id"] in sft_ids:
                raise RuntimeError(f"scenario_id {row['scenario_id']} overlaps between SFT and eval")
            if row["prompt"] in sft_prompts:
                raise RuntimeError(f"prompt of {row['scenario_id']} overlaps between SFT and eval")


def push_dataset_folder(folder: Path, repo_id: str, *, private: bool = True) -> None:
    """Upload a prepared dataset folder to HuggingFace Hub when explicitly requested."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/slate_audit_data"))
    parser.add_argument("--mode", choices=("all", "sft", "eval"), default="all")
    parser.add_argument("--train_count", type=int, default=2400)
    parser.add_argument("--val_count", type=int, default=200)
    parser.add_argument("--eval_count", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--push_sft_repo", default="", help="optional HF dataset repo id for SFT splits")
    parser.add_argument("--push_eval_repo", default="", help="optional HF dataset repo id for eval splits")
    parser.add_argument("--public", action="store_true", help="create pushed HF dataset repos as public")
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    sft_dir = args.output_dir / "sft"
    eval_dir = args.output_dir / "eval"
    if args.mode in ("all", "sft"):
        summary["sft"] = write_sft_splits(sft_dir, args.train_count, args.val_count, offset=args.offset)
    if args.mode in ("all", "eval"):
        summary["eval"] = write_eval_splits(eval_dir, args.eval_count, offset=args.offset)
    if args.mode == "all":
        verify_no_overlap(sft_dir, eval_dir)
        summary["overlap_verified"] = True
    if args.push_sft_repo:
        push_dataset_folder(sft_dir, args.push_sft_repo, private=not args.public)
        summary["pushed_sft"] = args.push_sft_repo
    if args.push_eval_repo:
        push_dataset_folder(eval_dir, args.push_eval_repo, private=not args.public)
        summary["pushed_eval"] = args.push_eval_repo
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
