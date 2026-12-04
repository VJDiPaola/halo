"""Scores a hosted model on generated scenarios through an OpenAI-compatible chat endpoint.

For calibrating difficulty before any GPU run. Hosted weights can be quantized, so these are not the submission's
numbers: those come from the eval that loads the model itself.

    python -m slate_audit.api_baseline --model openai/gpt-oss-20b --split val --count 60 --out runs/baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

from slate_audit.generator import SPLITS, generate
from slate_audit.prompts import render_prompt
from slate_audit.scenario import Scenario
from slate_audit.scoring import WEIGHTS, score_text

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _api_key(name: str) -> str:
    """The key from the environment, else from a `.env` in the working directory. Raises when neither holds it."""
    value = os.environ.get(name, "")
    env_file = Path(".env")
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition("=")
            if key.strip() == name:
                value = rest.strip().strip("\"'")
    if not value:
        raise SystemExit(f"{name} is not set in the environment or in ./.env")
    return value


def _complete(url: str, key: str, body: dict[str, Any], timeout: float, attempts: int = 4) -> dict[str, Any]:
    """One chat completion, retried on a transport error or a 429/5xx. Raises after the last attempt."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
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
            time.sleep(2**attempt * 3)
    raise error


def _chunk_text(chunk: Any) -> str:
    """The text of one content chunk; a thinking chunk nests its own chunk list under `thinking`."""
    if isinstance(chunk, str):
        return chunk
    inner = chunk.get("thinking") if chunk.get("type") == "thinking" else chunk.get("text", "")
    return "".join(map(_chunk_text, inner)) if isinstance(inner, list) else str(inner or "")


def _split_content(message: dict[str, Any]) -> tuple[str, str]:
    """(reply, reasoning) of a message whose content is a string (OpenRouter) or a chunk list (Mistral)."""
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if isinstance(content, str):
        return content, reasoning
    thinking = [chunk for chunk in content if isinstance(chunk, dict) and chunk.get("type") == "thinking"]
    answer = [chunk for chunk in content if chunk not in thinking]
    return "".join(map(_chunk_text, answer)), reasoning or "".join(map(_chunk_text, thinking))


def _run_one(scenario: Scenario, args: argparse.Namespace, key: str) -> dict[str, Any]:
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": render_prompt(scenario)}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        args.seed_field: args.seed,
        **json.loads(args.extra_body),
    }
    started = time.time()
    try:
        payload = _complete(args.url, key, body, args.timeout)
    except Exception as error:  # noqa: BLE001 - one failed request is recorded and scored 0, not fatal to the run
        return {"scenario_id": scenario.scenario_id, "error": repr(error), "reply": "", "score": 0.0, "parsed": False}
    message = payload["choices"][0]["message"]
    reply, reasoning = _split_content(message)
    score = score_text(scenario, reply)
    return {
        "scenario_id": scenario.scenario_id,
        "term_ids": list(scenario.term_ids),
        "domain_id": scenario.domain_id,
        "reply": reply,
        "reasoning": reasoning,
        "finish_reason": payload["choices"][0].get("finish_reason"),
        "usage": payload.get("usage", {}),
        "provider": payload.get("provider"),
        "seconds": round(time.time() - started, 1),
        "score": score.total,
        "parts": score.parts,
        "parsed": score.parsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model id at the endpoint, e.g. openai/gpt-oss-20b")
    parser.add_argument("--split", default="val", choices=sorted(SPLITS))
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--offset", type=int, default=0, help="index of the first scenario in the split")
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--url", default=OPENROUTER_URL)
    parser.add_argument("--key_env", default="OPENROUTER_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed_field", default="seed", help="the request field for the seed; Mistral: random_seed")
    parser.add_argument("--extra_body", default="{}", help="JSON object merged into every request body")
    parser.add_argument("--tag", default="", help="suffix for the output file names, to keep runs apart")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for one reply")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    key = _api_key(args.key_env)
    scenarios = [generate(args.split, args.offset + index) for index in range(args.count)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda scenario: _run_one(scenario, args, key), scenarios))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.replace('/', '__')}-{args.split}-{args.offset}-{args.count}{args.tag}"
    with (args.out / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)

    answered = [row for row in rows if "error" not in row]
    completion_tokens = [row["usage"].get("completion_tokens", 0) for row in answered]
    summary = {
        "model": args.model,
        "split": args.split,
        "offset": args.offset,
        "count": args.count,
        "temperature": args.temperature,
        "errors": len(rows) - len(answered),
        "parsed": sum(row["parsed"] for row in rows),
        "truncated": sum(row.get("finish_reason") == "length" for row in answered),
        "score": mean(row["score"] for row in rows),
        "parts": {name: mean(row["parts"][name] for row in answered) for name in WEIGHTS} if answered else {},
        "completion_tokens_mean": mean(completion_tokens) if answered else 0,
    }
    (args.out / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
