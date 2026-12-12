"""Scores a base or a trained model on the held-out Slate Audit splits, in one command on the Halo image.

    python -m slate_audit.evaluate --model unsloth/gpt-oss-20b-BF16 --seed 0

The model is loaded with Halo's own loader, one copy per visible GPU, each generating its share of the scenarios.
`--base_url` scores a served model through an OpenAI-compatible endpoint instead.
`--serve` starts that server here with vLLM.
`--raw_harmony` asks the server to keep special tokens so harmony channels are split here.
Results go to `--output_dir`, outside the repository tree by default.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

from slate_audit.dataset import EVAL_SPLITS
from slate_audit.generator import SPLITS, generate
from slate_audit.prompts import render_prompt
from slate_audit.scenario import Scenario
from slate_audit.scoring import WEIGHTS, score_text

_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_ANALYSIS = "<|channel|>analysis<|message|>"
_HARMONY_STOPS = ("<|return|>", "<|end|>", "<|endoftext|>")

Item = tuple[str, int, Scenario]


class Generator(Protocol):
    def generate(
        self, prompts: list[str], *, max_new_tokens: int, temperature: float, top_p: float, seed: int
    ) -> list[dict[str, Any]]: ...


def derive_row_seed(seed: int, split: str, index: int) -> int:
    """A 31-bit seed for one scenario of one run, so a run's draws do not depend on the order of its rows."""
    digest = hashlib.sha256(f"{seed}:{split}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _strip_harmony_stops(text: str) -> str:
    for marker in _HARMONY_STOPS:
        text = text.replace(marker, "")
    return text.strip()


def split_harmony_channels(raw_text: str) -> tuple[str, str]:
    """(reply, reasoning) of a decoded generation. A harmony generation's reply is its final channel alone, so
    an answer quoted in an analysis channel that never reached the final one earns nothing."""
    if _HARMONY_FINAL in raw_text:
        before, _, final_part = raw_text.rpartition(_HARMONY_FINAL)
        reasoning = before.replace(_HARMONY_ANALYSIS, "").replace("<|start|>assistant", "")
        return _strip_harmony_stops(final_part), _strip_harmony_stops(reasoning)
    if "<|channel|>" in raw_text:
        reasoning = raw_text.replace(_HARMONY_ANALYSIS, "").replace("<|start|>assistant", "")
        return "", _strip_harmony_stops(reasoning)
    return _strip_harmony_stops(raw_text.removeprefix("<|message|>")), ""


@contextlib.contextmanager
def served_model(
    model: str, *, chat_template: str, max_model_len: int, port: int = 8000, startup_timeout: float = 1800.0
) -> Iterator[str]:
    """Serves `model` with `vllm serve` on this machine and yields the server's `/v1` address; the server is
    stopped on exit."""
    if shutil.which("vllm") is None:
        raise RuntimeError(
            "--serve needs the vllm command of Halo's vLLM image; without --serve the model is loaded with Halo's loader"
        )
    server = subprocess.Popen(
        [
            *("vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port)),
            *("--chat-template", chat_template),
            *("--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.90"),
        ]
    )
    try:
        started = time.time()
        deadline = started + startup_timeout
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vLLM exited with status {server.returncode} before becoming healthy")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.time() >= deadline:
                raise TimeoutError(f"vLLM did not become healthy within {startup_timeout} seconds")
            time.sleep(5)
        sys.stderr.write(f"vLLM healthy after {time.time() - started:.1f}s\n")
        sys.stderr.flush()
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def _scenario_of(payload: dict[str, Any]) -> Scenario:
    raw = payload["scenario"]
    return Scenario.from_dict(json.loads(raw) if isinstance(raw, str) else raw)


def load_eval_scenarios(eval_data: str, splits: Sequence[str], count: int, offset: int) -> list[Item]:
    """(split, index, scenario) items: generated from their seeds, or read from a directory of `<split>.jsonl`
    files or a Hub dataset that `slate_audit.dataset` wrote. `count` 0 reads every row of a stored split."""
    items: list[Item] = []
    if eval_data == "generate":
        for split in splits:
            if split not in SPLITS:
                raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLITS)}")
            items += [(split, offset + index, generate(split, offset + index)) for index in range(count)]
        return items
    if Path(eval_data).is_dir():
        for split in splits:
            lines = (Path(eval_data) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            chosen = lines[offset : offset + count] if count > 0 else lines[offset:]
            items += [(split, offset + index, _scenario_of(json.loads(line))) for index, line in enumerate(chosen)]
        return items

    from datasets import load_dataset  # noqa: PLC0415 - absent on a host that only scores a served model

    for split in splits:
        rows = load_dataset(eval_data, data_files={split: f"{split}.jsonl"}, split=split)
        end = min(len(rows), offset + count) if count > 0 else len(rows)
        items += [(split, position, _scenario_of(rows[position])) for position in range(offset, end)]
    return items


def _result_row(split: str, scenario: Scenario, reply: str, **fields: Any) -> dict[str, Any]:
    score = score_text(scenario, reply)
    return {
        "scenario_id": scenario.scenario_id,
        "split": split,
        "domain_id": scenario.domain_id,
        "term_ids": list(scenario.term_ids),
        "reply": reply,
        **fields,
        "score": score.total,
        "parts": score.parts,
        "parsed": score.parsed,
    }


def run_local_shard(
    items: Sequence[Item], args: argparse.Namespace, shard: tuple[int, int], generator: Generator
) -> list[tuple[int, dict[str, Any]]]:
    """Scores every `shard[1]`-th item from `shard[0]` on, batched by prompt length; (position, row) pairs."""
    own = sorted(
        ((position, *items[position]) for position in range(shard[0], len(items), shard[1])),
        key=lambda entry: len(render_prompt(entry[3])),
    )
    scored = []
    for start in range(0, len(own), args.batch_size):
        batch = own[start : start + args.batch_size]
        records = generator.generate(
            [render_prompt(scenario) for _, _, _, scenario in batch],
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=derive_row_seed(args.seed, batch[0][1], batch[0][2]),
        )
        for (position, split, _, scenario), record in zip(batch, records, strict=True):
            reply, reasoning = split_harmony_channels(record["raw_text"])
            row = _result_row(
                split,
                scenario,
                reply,
                reasoning=reasoning,
                truncated=record["truncated"],
                completion_tokens=record["completion_tokens"],
                seconds=record["seconds"],
            )
            scored.append((position, row))
        sys.stderr.write(
            f"shard {shard[0]}/{shard[1]}: {len(scored)}/{len(own)} scenarios, "
            f"last batch {sum(record['seconds'] for record in records):.0f}s\n"
        )
        sys.stderr.flush()
    return scored


def _complete_http(url: str, api_key: str, body: dict[str, Any], timeout: float, attempts: int = 4) -> dict[str, Any]:
    """One chat completion, retried on a transport error or a 429/5xx. Raises after the last attempt."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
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


def _evaluate_http(items: Sequence[Item], args: argparse.Namespace) -> list[dict[str, Any]]:
    endpoint = args.base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"

    def run_one(item: Item) -> dict[str, Any]:
        split, index, scenario = item
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": render_prompt(scenario)}],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": derive_row_seed(args.seed, split, index),
        }
        if args.raw_harmony:
            body["skip_special_tokens"] = False
        started = time.time()
        try:
            payload = _complete_http(endpoint, api_key, body, args.timeout)
        except Exception as error:  # noqa: BLE001 - one failed request is recorded and scored 0, not fatal to the run
            return _result_row(
                split, scenario, "", error=repr(error), truncated=False, completion_tokens=0, seconds=0.0
            )
        choice = payload["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if not reasoning and "<|channel|>" in content:
            content, reasoning = split_harmony_channels(content)
        return _result_row(
            split,
            scenario,
            content,
            reasoning=reasoning,
            truncated=choice.get("finish_reason") == "length",
            completion_tokens=int((payload.get("usage") or {}).get("completion_tokens", 0)),
            seconds=round(time.time() - started, 2),
        )

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        return list(pool.map(run_one, items))


def _shard_path(args: argparse.Namespace, stem: str, shard: tuple[int, int]) -> Path:
    return args.output_dir / f"{stem}.shard{shard[0]}of{shard[1]}.jsonl"


def _evaluate_local(items: Sequence[Item], args: argparse.Namespace, stem: str, argv: list[str]) -> list[dict] | None:
    """Rows in item order, from one process per GPU. A shard worker writes its file and returns None."""
    from slate_audit.local_generation import LocalGenerator, count_gpus  # noqa: PLC0415 - needs the Halo image

    if args.shard:
        shard = tuple(int(part) for part in args.shard.split("/"))
        generator = LocalGenerator(
            args.model, attn_implementation=args.attn_implementation, trust_remote_code=args.trust_remote_code
        )
        with _shard_path(args, stem, shard).open("w", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps([position, row]) + "\n" for position, row in run_local_shard(items, args, shard, generator)
            )
        return None

    devices = [device for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if device]
    devices = devices or [str(index) for index in range(count_gpus())]
    devices = devices[: args.num_gpus or len(devices)][: max(1, len(items))]
    if not devices:
        raise RuntimeError("no GPU is visible; pass --base_url to score a served model instead")
    shards = [(index, len(devices)) for index in range(len(devices))]
    workers = [
        subprocess.Popen(
            [sys.executable, "-m", "slate_audit.evaluate", *argv, "--shard", f"{index}/{count}"],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[index]},
        )
        for index, count in shards
    ]
    failed = [shard for shard, worker in zip(shards, workers, strict=True) if worker.wait() != 0]
    if failed:
        raise RuntimeError(f"evaluation shards {failed} exited with an error; their output is above")
    scored: list[tuple[int, dict[str, Any]]] = []
    for shard in shards:
        path = _shard_path(args, stem, shard)
        scored += [tuple(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
        path.unlink()
    if sorted(position for position, _ in scored) != list(range(len(items))):
        raise RuntimeError("the evaluation shards did not cover every scenario exactly once")
    return [row for _, row in sorted(scored, key=lambda pair: pair[0])]


def summarize_rows(rows: Sequence[dict[str, Any]], splits: Sequence[str], args: argparse.Namespace) -> dict[str, Any]:
    """Scores by split, and their unweighted mean over the splits as the headline."""
    by_split = {}
    for split in splits:
        own = [row for row in rows if row["split"] == split]
        if own:
            by_split[split] = {
                "count": len(own),
                "errors": sum("error" in row for row in own),
                "parsed": sum(bool(row["parsed"]) for row in own),
                "truncated": sum(bool(row["truncated"]) for row in own),
                "score": mean(row["score"] for row in own),
                "parts": {name: mean(row["parts"][name] for row in own) for name in WEIGHTS},
                "completion_tokens_mean": mean(row["completion_tokens"] for row in own),
            }
    return {
        "model": args.model,
        "eval_data": args.eval_data,
        "splits": list(splits),
        "count_per_split": args.count,
        "offset": args.offset,
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "headline_score": mean(entry["score"] for entry in by_split.values()) if by_split else 0.0,
        "completion_tokens_total": sum(row["completion_tokens"] for row in rows),
        "by_split": by_split,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or checkpoint directory; a served name with --base_url")
    parser.add_argument("--eval_data", default="generate", help="'generate', a directory of <split>.jsonl or a Hub id")
    parser.add_argument("--splits", default=",".join(EVAL_SPLITS), help="comma-separated split names")
    parser.add_argument("--count", type=int, default=100, help="scenarios per split; 0 reads a stored split whole")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=16, help="prompts per generation batch on each GPU")
    parser.add_argument("--num_gpus", type=int, default=0, help="GPUs to use; 0 takes every visible one")
    parser.add_argument("--attn_implementation", default=None, help="unset takes Halo's pick for the model and GPU")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--base_url", default="", help="score a served model at this OpenAI-compatible endpoint")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="serve --model with vLLM on this machine and score it through that server; needs Halo's vLLM image",
    )
    parser.add_argument(
        "--chat_template",
        default="jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        help="chat template of the --serve server",
    )
    parser.add_argument("--max_model_len", type=int, default=65536, help="context length of the --serve server")
    parser.add_argument(
        "--raw_harmony",
        action="store_true",
        help="with --base_url, ask the server to keep special tokens so the reply is split by its harmony channels here",
    )
    parser.add_argument("--api_key", default="")
    parser.add_argument("--max_workers", type=int, default=16, help="concurrent requests with --base_url")
    parser.add_argument("--timeout", type=float, default=1200.0, help="seconds to wait for one reply with --base_url")
    parser.add_argument("--output_dir", type=Path, default=Path("/tmp/slate_audit_eval"))
    parser.add_argument("--tag", default="", help="suffix for the output file names, to keep runs apart")
    parser.add_argument("--shard", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.serve and args.base_url:
        parser.error("--serve cannot be used together with --base_url")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    splits = tuple(part.strip() for part in args.splits.split(",") if part.strip())
    items = load_eval_scenarios(args.eval_data, splits, args.count, args.offset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.strip('/').replace('/', '__').replace(':', '_')}-seed{args.seed}{args.tag}"

    started = time.time()
    if args.serve:
        with served_model(args.model, chat_template=args.chat_template, max_model_len=args.max_model_len) as base_url:
            args.base_url = base_url
            rows = _evaluate_http(items, args)
    else:
        rows = _evaluate_http(items, args) if args.base_url else _evaluate_local(items, args, stem, raw_argv)
    if rows is None:
        return
    summary = {**summarize_rows(rows, splits, args), "wall_seconds": round(time.time() - started, 1)}
    with (args.output_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    (args.output_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
