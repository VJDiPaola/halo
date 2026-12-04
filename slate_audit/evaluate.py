"""One-command evaluation of a base or fine-tuned model on Slate Audit splits inside the Halo image.

Supports direct HuggingFace `transformers` generation (single-GPU `python` or multi-GPU `torchrun`) and
OpenAI-compatible HTTP endpoints (`--base_url`), writing outputs outside the repository tree by default.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

from slate_audit.dataset import EVAL_SPLITS
from slate_audit.generator import SPLITS, generate
from slate_audit.prompts import render_prompt
from slate_audit.scenario import Scenario
from slate_audit.scoring import WEIGHTS, score_text

_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
_HARMONY_STOPS = ("<|return|>", "<|end|>", "<|endoftext|>")
_HARMONY_TEMPLATE = Path("jinja-templates/gpt-oss/gpt-oss-harmony.jinja")


def derive_row_seed(seed: int, split: str, index: int) -> int:
    """Deterministic 31-bit per-row seed matching Halo's evaluation convention."""
    digest = hashlib.sha256(f"{seed}:{split}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _strip_harmony_stops(text: str) -> str:
    cleaned = text
    for marker in _HARMONY_STOPS:
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def split_harmony_channels(raw_text: str) -> tuple[str, str]:
    """Return `(reply, reasoning)` from raw decoded text, isolating Harmony's `final` channel when used."""
    if _HARMONY_FINAL in raw_text:
        before, _, final_part = raw_text.rpartition(_HARMONY_FINAL)
        reasoning = before.replace(_HARMONY_ANALYSIS, "").replace("<|start|>assistant", "")
        return _strip_harmony_stops(final_part), _strip_harmony_stops(reasoning)
    if "<|channel|>" in raw_text:
        reasoning = raw_text.replace(_HARMONY_ANALYSIS, "").replace("<|start|>assistant", "")
        return "", _strip_harmony_stops(reasoning)
    cleaned = raw_text
    if cleaned.startswith("<|message|>"):
        cleaned = cleaned[len("<|message|>") :]
    return _strip_harmony_stops(cleaned), ""


def load_eval_scenarios(
    eval_data: str, splits: Sequence[str], count: int, offset: int
) -> list[tuple[str, int, Scenario]]:
    """Load `(split, index, scenario)` items from `generate`, a local JSONL directory, or a Hub dataset."""
    items: list[tuple[str, int, Scenario]] = []
    if eval_data == "generate":
        for split in splits:
            if split not in SPLITS:
                raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
            for index in range(count):
                items.append((split, offset + index, generate(split, offset + index)))
        return items

    local_dir = Path(eval_data)
    if local_dir.is_dir():
        for split in splits:
            lines = (local_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            selected = lines[offset : offset + count] if count > 0 else lines[offset:]
            for index, line in enumerate(selected):
                payload = json.loads(line)
                raw_scenario = payload["scenario"]
                data = json.loads(raw_scenario) if isinstance(raw_scenario, str) else raw_scenario
                items.append((split, offset + index, Scenario.from_dict(data)))
        return items

    from datasets import load_dataset  # noqa: PLC0415

    for split in splits:
        ds = load_dataset(eval_data, split=split)
        end = min(len(ds), offset + count) if count > 0 else len(ds)
        for pos in range(offset, end):
            raw_scenario = ds[pos]["scenario"]
            data = json.loads(raw_scenario) if isinstance(raw_scenario, str) else raw_scenario
            items.append((split, pos, Scenario.from_dict(data)))
    return items


def _complete_http(url: str, api_key: str, body: dict[str, Any], timeout: float, attempts: int = 4) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            if "choices" in payload:
                return payload
            error: Exception = RuntimeError(f"no choices in response: {json.dumps(payload)[:300]}")
        except urllib.error.HTTPError as http_error:
            if http_error.code not in (408, 429) and http_error.code < 500:
                raise
            error = http_error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as transport_error:
            error = transport_error
        if attempt + 1 < attempts:
            time.sleep(2**attempt * 2)
    raise error


def _extract_http_message(message: dict[str, Any]) -> tuple[str, str]:
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if isinstance(content, list):
        thinking_parts = [chunk for chunk in content if isinstance(chunk, dict) and chunk.get("type") == "thinking"]
        text_parts = [chunk for chunk in content if chunk not in thinking_parts]
        content = "".join(
            str(chunk.get("text", "")) if isinstance(chunk, dict) else str(chunk) for chunk in text_parts
        )
    if not reasoning and "<|channel|>" in content:
        return split_harmony_channels(content)
    return content, reasoning


def _evaluate_http(items: list[tuple[str, int, Scenario]], args: argparse.Namespace) -> list[dict[str, Any]]:
    endpoint = args.base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"

    def run_one(entry: tuple[str, int, Scenario]) -> dict[str, Any]:
        split, index, scenario = entry
        row_seed = derive_row_seed(args.seed, split, index)
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [{"role": "user", "content": render_prompt(scenario)}],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": row_seed,
        }
        started = time.time()
        try:
            payload = _complete_http(endpoint, api_key, body, args.timeout)
        except Exception as error:  # noqa: BLE001
            return {
                "scenario_id": scenario.scenario_id,
                "split": split,
                "domain_id": scenario.domain_id,
                "term_ids": list(scenario.term_ids),
                "error": repr(error),
                "reply": "",
                "truncated": False,
                "completion_tokens": 0,
                "seconds": round(time.time() - started, 2),
                "score": 0.0,
                "parts": dict.fromkeys(WEIGHTS, 0.0),
                "parsed": False,
            }
        choice = payload["choices"][0]
        reply, reasoning = _extract_http_message(choice["message"])
        score = score_text(scenario, reply)
        usage = payload.get("usage") or {}
        return {
            "scenario_id": scenario.scenario_id,
            "split": split,
            "domain_id": scenario.domain_id,
            "term_ids": list(scenario.term_ids),
            "reply": reply,
            "reasoning": reasoning,
            "truncated": choice.get("finish_reason") == "length",
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "seconds": round(time.time() - started, 2),
            "score": score.total,
            "parts": score.parts,
            "parsed": score.parsed,
        }

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        return list(pool.map(run_one, items))


def _resolve_attn_implementation(model_type: str | None, requested: str, device: Any) -> str:
    import torch  # noqa: PLC0415

    if requested != "auto":
        return requested
    if model_type == "gpt_oss":
        has_fa4 = importlib.util.find_spec("flash_attn.cute") is not None
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 10 and has_fa4:
            return "flash_attention_4"
        return "eager"
    return "sdpa"


def _resolve_adapter_base(model_name_or_path: str) -> str | None:
    local_cfg = Path(model_name_or_path) / "adapter_config.json"
    if local_cfg.is_file():
        return json.loads(local_cfg.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if Path(model_name_or_path).exists():
        return None
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError  # noqa: PLC0415

    try:
        cfg_path = hf_hub_download(repo_id=model_name_or_path, filename="adapter_config.json")
    except (EntryNotFoundError, RepositoryNotFoundError, OSError):
        return None
    return json.loads(Path(cfg_path).read_text(encoding="utf-8")).get("base_model_name_or_path")


def _load_local_model(args: argparse.Namespace, local_rank: int, world_size: int) -> tuple[Any, Any, Any, set[int]]:
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    adapter_base = _resolve_adapter_base(args.model)
    base_source = adapter_base or args.model
    config = AutoConfig.from_pretrained(base_source, trust_remote_code=args.trust_remote_code)
    model_type = getattr(config, "model_type", None)
    attn_impl = _resolve_attn_implementation(model_type, args.attn_implementation, device)

    if importlib.util.find_spec("halo") is not None and device.type == "cuda":
        from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415

        attn_impl = apply_family_patches(config, attn_impl) or attn_impl

    tokenizer_source = args.model if Path(args.model, "tokenizer_config.json").is_file() else base_source
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=args.trust_remote_code)
    if model_type == "gpt_oss" and _HARMONY_TEMPLATE.is_file():
        tokenizer.chat_template = _HARMONY_TEMPLATE.read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    device_map: Any = {"": device} if (world_size > 1 or torch.cuda.device_count() <= 1) else "auto"
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_source,
        config=config,
        dtype=dtype,
        attn_implementation=attn_impl,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
    )
    if adapter_base is not None:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, args.model)
    model.eval()

    if importlib.util.find_spec("halo") is not None:
        from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
        from halo.models.attention.selection import verify_live_sinks_carried  # noqa: PLC0415

        finalize_loaded_model(model)
        verify_live_sinks_carried(model)

    eos_ids: set[int] = set()
    for candidate in (tokenizer.eos_token_id, getattr(config, "eos_token_id", None)):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple)):
            eos_ids.update(x for x in candidate if isinstance(x, int))
    try:
        gen_cfg = GenerationConfig.from_pretrained(base_source)
        extra_eos = getattr(gen_cfg, "eos_token_id", None)
        if isinstance(extra_eos, int) and extra_eos != tokenizer.pad_token_id:
            eos_ids.add(extra_eos)
        elif isinstance(extra_eos, (list, tuple)):
            eos_ids.update(x for x in extra_eos if isinstance(x, int) and x != tokenizer.pad_token_id)
    except OSError:
        pass
    return model, tokenizer, device, eos_ids


def _evaluate_transformers(items: list[tuple[str, int, Scenario]], args: argparse.Namespace) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    import torch.distributed as dist  # noqa: PLC0415

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

    model, tokenizer, device, eos_ids = _load_local_model(args, local_rank, world_size)
    indexed_local = [(pos, items[pos]) for pos in range(rank, len(items), world_size)]
    encoded: list[tuple[int, str, int, Scenario, list[int]]] = []
    for pos, (split, index, scenario) in indexed_local:
        messages = [{"role": "user", "content": render_prompt(scenario)}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        encoded.append((pos, split, index, scenario, prompt_ids))
    encoded.sort(key=lambda item: len(item[4]))

    pad_id = tokenizer.pad_token_id
    eos_list = sorted(eos_ids)
    local_results: list[tuple[int, dict[str, Any]]] = []
    for start in range(0, len(encoded), args.batch_size):
        batch = encoded[start : start + args.batch_size]
        width = max(len(item[4]) for item in batch)
        input_ids = torch.tensor([[pad_id] * (width - len(item[4])) + item[4] for item in batch], device=device)
        attention_mask = torch.tensor(
            [[0] * (width - len(item[4])) + [1] * len(item[4]) for item in batch], device=device
        )
        batch_seed = derive_row_seed(args.seed, batch[0][1], batch[0][2])
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": eos_list,
            "use_cache": True,
        }
        if args.temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": args.temperature, "top_p": args.top_p})
        else:
            gen_kwargs["do_sample"] = False

        started = time.time()
        with torch.inference_mode():
            outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        elapsed = round((time.time() - started) / len(batch), 2)

        for row_offset, (pos, split, _index, scenario, _prompt_ids) in enumerate(batch):
            gen_tokens = outputs[row_offset, width:].tolist()
            stop_at = next((idx for idx, tok in enumerate(gen_tokens) if tok in eos_ids), None)
            hit_eos = stop_at is not None
            trimmed = gen_tokens[:stop_at] if stop_at is not None else gen_tokens
            truncated = (not hit_eos) and len(gen_tokens) >= args.max_tokens
            raw_text = tokenizer.decode(trimmed, skip_special_tokens=False)
            reply, reasoning = split_harmony_channels(raw_text)
            score = score_text(scenario, reply)
            local_results.append(
                (
                    pos,
                    {
                        "scenario_id": scenario.scenario_id,
                        "split": split,
                        "domain_id": scenario.domain_id,
                        "term_ids": list(scenario.term_ids),
                        "reply": reply,
                        "reasoning": reasoning,
                        "truncated": truncated,
                        "completion_tokens": len(trimmed) + (1 if hit_eos else 0),
                        "seconds": elapsed,
                        "score": score.total,
                        "parts": score.parts,
                        "parsed": score.parsed,
                    },
                )
            )

    if world_size > 1:
        gathered: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered, local_results)
        dist.destroy_process_group()
        merged = [pair for shard in gathered for pair in shard]
    else:
        merged = local_results
    merged.sort(key=lambda pair: pair[0])
    return [row for _, row in merged]


def summarize_rows(rows: Sequence[dict[str, Any]], splits: Sequence[str], args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate overall and per-split scores, part scores, truncation rates, and token usage."""
    by_split: dict[str, Any] = {}
    for split in splits:
        sub = [row for row in rows if row["split"] == split]
        if not sub:
            continue
        by_split[split] = {
            "count": len(sub),
            "errors": sum("error" in row for row in sub),
            "parsed": sum(bool(row["parsed"]) for row in sub),
            "truncated": sum(bool(row["truncated"]) for row in sub),
            "score": mean(row["score"] for row in sub),
            "parts": {name: mean(row["parts"][name] for row in sub) for name in WEIGHTS},
            "completion_tokens_mean": mean(row["completion_tokens"] for row in sub),
        }
    headline = mean(by_split[split]["score"] for split in splits if split in by_split) if by_split else 0.0
    return {
        "model": args.model,
        "eval_data": args.eval_data,
        "splits": list(splits),
        "count_per_split": args.count,
        "offset": args.offset,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "headline_score": headline,
        "overall_mean": mean(row["score"] for row in rows) if rows else 0.0,
        "by_split": by_split,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub ID, local checkpoint/adapter path, or served model name")
    parser.add_argument("--eval_data", default="generate", help="'generate', local JSONL dir, or HF dataset repo")
    parser.add_argument("--splits", default=",".join(EVAL_SPLITS), help="comma-separated split names")
    parser.add_argument("--count", type=int, default=100, help="scenarios per split (0 = all when reading a dataset)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=24576)
    parser.add_argument("--batch_size", type=int, default=16, help="per-GPU batch size for local transformers eval")
    parser.add_argument("--attn_implementation", default="auto")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--base_url", default="", help="optional OpenAI-compatible server URL (vLLM/SGLang)")
    parser.add_argument("--api_key", default="")
    parser.add_argument("--max_workers", type=int, default=16, help="concurrency when --base_url is set")
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/slate_audit_eval"))
    parser.add_argument("--tag", default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    splits = tuple(part.strip() for part in args.splits.split(",") if part.strip())
    items = load_eval_scenarios(args.eval_data, splits, args.count, args.offset)
    rows = _evaluate_http(items, args) if args.base_url else _evaluate_transformers(items, args)

    if int(os.environ.get("RANK", "0")) != 0:
        return
    summary = summarize_rows(rows, splits, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.strip("/").replace("/", "__").replace(":", "_")
    stem = f"{safe_model}-seed{args.seed}{args.tag}"
    with (args.output_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.output_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
