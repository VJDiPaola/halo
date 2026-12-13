"""Tests for the worked-derivation writer, dataset builder, SFT config, and evaluation harness."""

from __future__ import annotations

import json
import operator
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import jinja2
import pytest

from slate_audit import evaluate
from slate_audit.dataset import build_eval_row, build_sft_row, verify_no_overlap, write_eval_splits, write_sft_splits
from slate_audit.derivation import derive_audit, render_derivation
from slate_audit.domains import DOMAINS
from slate_audit.evaluate import (
    derive_row_seed,
    load_eval_scenarios,
    parse_args,
    run_local_shard,
    served_model,
    split_harmony_channels,
)
from slate_audit.prompts import reference_answer
from slate_audit.scoring import WEIGHTS, score_text

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HARMONY_PATH = _REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
_SFT_CONFIG_PATH = _REPO_ROOT / "slate_audit" / "configs" / "gptoss_20b_sft.yaml"
_INTERNAL_LIMIT_IDS = frozenset(
    spec.limit_id for domain in DOMAINS.values() for spec in (*domain.capacities, *domain.commitments)
)


def test_derivations_score_one_and_leak_no_internal_ids(scenarios, dead_end_scenarios):
    for split, rows in scenarios.items():
        cases = rows[:15] + (dead_end_scenarios if split == "train" else [])
        for scenario in cases:
            derived = derive_audit(scenario)
            for step_num in range(1, 7):
                assert f"Step {step_num} -" in derived.thinking
            for limit_id in _INTERNAL_LIMIT_IDS:
                assert f"({limit_id})" not in derived.thinking
                assert f"{limit_id}=" not in derived.thinking
            score = score_text(scenario, json.dumps(derived.answer))
            assert score.parsed
            assert score.total == pytest.approx(1.0)
            assert score.parts == dict.fromkeys(WEIGHTS, 1.0)
            assert render_derivation(scenario) == derived.thinking


def test_derivation_verdicts_follow_from_the_values_they_quote(scenarios, dead_end_scenarios):
    """Every numeric check a derivation writes is redone from its own text: the threshold its Step 1 gives a
    reading against the value each row quotes for it. A wrong operator, threshold or value would train."""
    compare = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}
    checked = 0
    for split, split_scenarios in scenarios.items():
        cases = split_scenarios + (dead_end_scenarios if split == "train" else [])
        for scenario in cases:
            thinking = derive_audit(scenario).thinking
            legend = {
                label: (compare[op], int(threshold))
                for label, op, threshold in re.findall(
                    r"^- ([ABC]\d): .*? (>=|<=|>|<) \D{0,2}(\d+)\D{0,3}$", thinking, flags=re.MULTILINE
                )
            }
            for label, verdict, value in re.findall(r"([ABC]\d) (yes|no) \(\D{0,2}(\d+)\D{0,3}\)", thinking):
                if label in legend:
                    holds, threshold = legend[label]
                    assert (verdict == "yes") == holds(int(value), threshold), (scenario.scenario_id, label, value)
                    checked += 1
            row_start = re.compile(r"- (P\d+ (cleared|declined)|[A-Z]\d\d): ")
            rows = [line for line in thinking.splitlines() if row_start.match(line)]
            assert len(rows) == len(scenario.slate) + sum(len(own) for own in scenario.precedents.values())
    assert checked > 500


def test_dead_end_derivations_exhaust_every_option(dead_end_scenarios):
    for scenario in dead_end_scenarios:
        derived = derive_audit(scenario)
        total = 3 ** len(scenario.term_ids) * (1 + len(scenario.guards))
        assert f"Step 6 - Minimal working amendment ({total} options;" in derived.thinking
        assert derived.thinking.endswith("No option works.\nAmendment: none.")
        counters = [
            tuple(map(int, match)) for match in re.findall(r"^- (\d+)/(\d+) \(", derived.thinking, re.MULTILINE)
        ]
        assert counters == [(position, total) for position in range(1, total + 1)]
        assert derived.answer["amendment"] is None
        assert score_text(scenario, json.dumps(derived.answer)).total == pytest.approx(1.0)
        assert build_sft_row(scenario)["messages"]


def test_solvable_derivation_counters_stop_at_the_working_option(scenarios):
    rows = [scenario for index, scenario in enumerate(scenarios["train"][:20]) if index % 10 != 9][:10]
    for scenario in rows:
        thinking = derive_audit(scenario).thinking
        total = 3 ** len(scenario.term_ids) * (1 + len(scenario.guards))
        counters = [tuple(map(int, match)) for match in re.findall(r"^- (\d+)/(\d+) \(", thinking, re.MULTILINE)]
        assert counters == [(position, total) for position in range(1, len(counters) + 1)]
        assert len(counters) <= total
        assert thinking.count("  -> works.") == 1
        assert thinking.rfind("  -> works.") > thinking.rfind(f"- {len(counters)}/{total} (")


def test_sft_rows_render_under_gpt_oss_harmony_template(scenarios):
    template = jinja2.Environment().from_string(_HARMONY_PATH.read_text(encoding="utf-8"))
    row = build_sft_row(scenarios["train"][0])
    messages = row["messages"]
    rendered = template.render(messages=messages, add_generation_prompt=False, strftime_now=lambda _fmt: "2026-12-04")
    assert "<|start|>assistant<|channel|>analysis<|message|>Step 1 -" in rendered
    assert "<|end|><|start|>assistant<|channel|>final<|message|>{" in rendered
    assert rendered.endswith("<|return|>")

    # The user turn's null `thinking`, which keeps the two messages' keys alike, renders as no key at all does.
    assert set(messages[0]) == set(messages[1])
    assert messages[0]["thinking"] is None
    bare = [{"role": "user", "content": messages[0]["content"]}, messages[1]]
    rendered_bare = template.render(messages=bare, add_generation_prompt=False, strftime_now=lambda _fmt: "2026-12-04")
    assert rendered_bare == rendered


def test_dataset_writer_and_overlap_guard(tmp_path):
    sft_dir = tmp_path / "sft"
    eval_dir = tmp_path / "eval"
    sft_summary = write_sft_splits(sft_dir, train_count=4, val_count=2)
    eval_summary = write_eval_splits(eval_dir, count_per_split=2)
    assert sft_summary["train"] == 4
    assert sft_summary["validation"] == 2
    assert eval_summary["splits"] == {"test_id": 2, "test_term": 2, "test_ood": 2}
    verify_no_overlap(sft_dir, eval_dir)

    loaded = load_eval_scenarios(str(eval_dir), ("test_id", "test_ood"), count=0, offset=0)
    assert len(loaded) == 4

    leaked = build_eval_row(load_eval_scenarios("generate", ("train",), count=1, offset=0)[0][2])
    (eval_dir / "test_id.jsonl").write_text(json.dumps(leaked) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="overlaps"):
        verify_no_overlap(sft_dir, eval_dir)


def test_sft_recipe_references_valid_files():
    text = _SFT_CONFIG_PATH.read_text(encoding="utf-8")
    kv: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-") or ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        kv[key.strip()] = value.strip()
    assert kv["model_name_or_path"] == "unsloth/gpt-oss-20b-BF16"
    assert kv["conversation_field"] == "messages"
    assert kv["assistant_message_template"] == "<|start|>assistant"
    assert kv["reset_sinks"] == "false"
    assert (_REPO_ROOT / kv["chat_template"]).is_file()


def test_serve_and_base_url_are_exclusive():
    with pytest.raises(SystemExit):
        parse_args(["--model", "m", "--serve", "--base_url", "http://x"])


def test_served_model_needs_the_vllm_command(monkeypatch):
    monkeypatch.setattr("slate_audit.evaluate.shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="vllm"), served_model("m", chat_template="t", max_model_len=123):
        pass


class _RunningProcess:
    instances = []

    def __init__(self, argv):
        self.argv = argv
        self.returncode = None
        self.terminated = False
        self.__class__.instances.append(self)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9


class _HealthyResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_served_model_starts_the_server_and_stops_it_on_exit(monkeypatch):
    _RunningProcess.instances = []
    monkeypatch.setattr("slate_audit.evaluate.shutil.which", lambda _name: "/bin/vllm")
    monkeypatch.setattr("slate_audit.evaluate.subprocess.Popen", _RunningProcess)
    monkeypatch.setattr("slate_audit.evaluate.urllib.request.urlopen", lambda *args, **kwargs: _HealthyResponse())

    with served_model("model-name", chat_template="template.jinja", max_model_len=12345) as base_url:
        assert base_url == "http://127.0.0.1:8000/v1"

    process = _RunningProcess.instances[0]
    assert process.argv == [
        "vllm",
        "serve",
        "model-name",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--chat-template",
        "template.jinja",
        "--max-model-len",
        "12345",
        "--gpu-memory-utilization",
        "0.90",
    ]
    assert process.terminated


def test_served_model_raises_when_the_process_exits_first(monkeypatch):
    class DeadProcess(_RunningProcess):
        def __init__(self, argv):
            super().__init__(argv)
            self.returncode = 3

    monkeypatch.setattr("slate_audit.evaluate.shutil.which", lambda _name: "/bin/vllm")
    monkeypatch.setattr("slate_audit.evaluate.subprocess.Popen", DeadProcess)

    def no_server(*args, **kwargs):
        raise OSError("no server")

    monkeypatch.setattr("slate_audit.evaluate.urllib.request.urlopen", no_server)
    with pytest.raises(RuntimeError, match="status 3"), served_model("m", chat_template="t", max_model_len=123):
        pass


def test_split_harmony_channels_isolates_final_channel():
    reply, reasoning = split_harmony_channels(
        '<|channel|>analysis<|message|> draft {"purpose_met": true}<|end|>'
        '<|start|>assistant<|channel|>final<|message|>{"purpose_met": false}<|return|>'
    )
    assert reply == '{"purpose_met": false}'
    assert 'draft {"purpose_met": true}' in reasoning

    trunc_reply, trunc_reasoning = split_harmony_channels(
        '<|channel|>analysis<|message|>quoting example {"purpose_met": false}'
    )
    assert trunc_reply == ""
    assert "quoting example" in trunc_reasoning

    plain_reply, plain_reasoning = split_harmony_channels('<|message|>{"purpose_met": true}<|return|>')
    assert plain_reply == '{"purpose_met": true}'
    assert plain_reasoning == ""


def test_derive_row_seed_is_31bit_and_distinct():
    first = derive_row_seed(0, "test_id", 0)
    second = derive_row_seed(1, "test_id", 0)
    third = derive_row_seed(0, "test_ood", 0)
    assert 0 <= first <= 0x7FFFFFFF
    assert len({first, second, third}) == 3
    assert derive_row_seed(0, "test_id", 0) == first


def test_evaluate_http_end_to_end_scores_gold_one(tmp_path):
    eval_dir = tmp_path / "eval_data"
    write_eval_splits(eval_dir, count_per_split=2, splits=("test_id", "test_ood"))
    items = load_eval_scenarios(str(eval_dir), ("test_id", "test_ood"), count=0, offset=0)
    gold_by_prompt = {
        build_eval_row(scenario)["prompt"]: json.dumps(reference_answer(scenario)) for _, _, scenario in items
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            prompt = body["messages"][0]["content"]
            payload = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": gold_by_prompt[prompt], "reasoning": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_dir = tmp_path / "out"
        evaluate.main(
            [
                "--model",
                "mock-gold",
                "--eval_data",
                str(eval_dir),
                "--splits",
                "test_id,test_ood",
                "--count",
                "0",
                "--seed",
                "7",
                "--base_url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--output_dir",
                str(out_dir),
            ]
        )
    finally:
        server.shutdown()
        server.server_close()

    summary = json.loads((out_dir / "mock-gold-seed7.summary.json").read_text(encoding="utf-8"))
    assert summary["headline_score"] == pytest.approx(1.0)
    assert summary["by_split"]["test_id"]["score"] == pytest.approx(1.0)
    assert summary["by_split"]["test_ood"]["score"] == pytest.approx(1.0)


def test_evaluate_http_raw_harmony_splits_channels_and_marks_request(tmp_path):
    eval_dir = tmp_path / "eval_data"
    write_eval_splits(eval_dir, count_per_split=1, splits=("test_id",))
    items = load_eval_scenarios(str(eval_dir), ("test_id",), count=0, offset=0)
    gold = json.dumps(reference_answer(items[0][2]))
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            bodies.append(json.loads(self.rfile.read(length)))
            payload = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<|channel|>analysis<|message|>some thinking<|end|>"
                            "<|start|>assistant<|channel|>final<|message|>" + gold,
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
            encoded = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for tag, extra in (("raw", ["--raw_harmony"]), ("plain", [])):
            out_dir = tmp_path / tag
            evaluate.main(
                [
                    "--model",
                    "mock-gold",
                    "--eval_data",
                    str(eval_dir),
                    "--splits",
                    "test_id",
                    "--count",
                    "0",
                    "--seed",
                    "7",
                    "--base_url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    "--output_dir",
                    str(out_dir),
                    "--tag",
                    tag,
                    *extra,
                ]
            )
    finally:
        server.shutdown()
        server.server_close()

    assert bodies[0]["skip_special_tokens"] is False
    assert "skip_special_tokens" not in bodies[1]
    rows = [
        json.loads(line)
        for line in (tmp_path / "raw" / "mock-gold-seed7raw.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["score"] == pytest.approx(1.0)
    assert rows[0]["reply"] == gold
    assert rows[0]["reasoning"] == "some thinking"


class _GoldGenerator:
    """Answers each prompt with its reference answer in a harmony final channel, and records its batches."""

    def __init__(self, gold_by_prompt):
        self.gold_by_prompt = gold_by_prompt
        self.batches = []

    def generate(self, prompts, *, max_new_tokens, temperature, top_p, seed):
        self.batches.append((len(prompts), seed))
        return [
            {
                "raw_text": "<|channel|>analysis<|message|>work<|end|><|start|>assistant<|channel|>final<|message|>"
                + self.gold_by_prompt[prompt],
                "completion_tokens": 7,
                "truncated": False,
                "seconds": 0.1,
            }
            for prompt in prompts
        ]


def test_local_shards_cover_every_item_once_and_score_in_place():
    items = load_eval_scenarios("generate", ("test_id", "test_ood"), count=5, offset=0)
    gold = {build_eval_row(scenario)["prompt"]: json.dumps(reference_answer(scenario)) for _, _, scenario in items}
    args = parse_args(["--model", "m", "--batch_size", "2", "--seed", "3"])
    generator = _GoldGenerator(gold)
    scored = [pair for index in range(3) for pair in run_local_shard(items, args, (index, 3), generator)]
    assert sorted(position for position, _ in scored) == list(range(len(items)))
    for position, row in scored:
        assert row["scenario_id"] == items[position][2].scenario_id
        assert row["split"] == items[position][0]
        assert row["score"] == pytest.approx(1.0)
        assert row["reasoning"] == "work"
    assert all(size <= 2 for size, _ in generator.batches)
    # The same run draws the same seeds again, and another --seed draws others.
    again = _GoldGenerator(gold)
    run_local_shard(items, args, (0, 3), again)
    assert again.batches == list(generator.batches[: len(again.batches)])
    other = _GoldGenerator(gold)
    run_local_shard(items, parse_args(["--model", "m", "--batch_size", "2", "--seed", "4"]), (0, 3), other)
    assert [seed for _, seed in other.batches] != [seed for _, seed in again.batches]
