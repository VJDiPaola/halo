"""Batched generation on one GPU from a checkpoint loaded through Halo's own single-process loader.

Imported only where torch and Halo exist, which is inside the Halo image.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from halo.data.chat_render import render_generation_prompt, tokenize_rendered
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.parallel.frozen_models import load_frozen_auxiliary_model


def count_gpus() -> int:
    return torch.cuda.device_count()


class LocalGenerator:
    """A model and its tokenizer on `cuda:0`, generating replies to single-turn prompts in padded batches."""

    def __init__(self, model_path: str, *, attn_implementation: str | None, trust_remote_code: bool) -> None:
        if (Path(model_path) / "adapter_config.json").is_file():
            raise ValueError(
                f"{model_path} is an adapter directory. Evaluate the merged checkpoint a merge_expert_lora_on_save "
                f"run writes, or merge the adapter first (halo run merge-peft-adapters)."
            )
        if not torch.cuda.is_available():
            raise RuntimeError("local evaluation needs a GPU; pass --base_url to score a served model instead")
        self.device = torch.device("cuda:0")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            raise ValueError(f"the tokenizer of {model_path} has no pad token, which batched generation needs")
        # reset_sinks=False: a served gpt-oss keeps its attention sinks live, and without them it degenerates.
        self.model = load_frozen_auxiliary_model(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            reset_sinks=False,
            device_map={"": self.device},
            download_tag=None,
        )
        self.model.eval()
        self.eos_ids = sorted(resolve_eos_token_ids(self.tokenizer, self.model.config, self.model.generation_config))

    def _prompt_ids(self, prompt: str) -> list[int]:
        text = render_generation_prompt(self.tokenizer, [{"role": "user", "content": prompt}])
        return tokenize_rendered(self.tokenizer, text, for_generation=True, truncation=False, padding=False)[
            "input_ids"
        ]

    def generate(
        self, prompts: list[str], *, max_new_tokens: int, temperature: float, top_p: float, seed: int
    ) -> list[dict[str, Any]]:
        """One record per prompt: the raw decoded text up to its stop token, its token count, whether it was cut
        at `max_new_tokens`, and the batch's wall seconds shared equally."""
        rows = [self._prompt_ids(prompt) for prompt in prompts]
        width = max(map(len, rows))
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=self.device)
        attention_mask = torch.tensor(
            [[0] * (width - len(row)) + [1] * len(row) for row in rows], device=self.device
        )
        sampling: dict[str, Any] = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        if temperature > 0.0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": 0}
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        started = time.time()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad,
                eos_token_id=self.eos_ids,
                **sampling,
            )
        seconds = (time.time() - started) / len(rows)
        records = []
        for generated in output[:, width:].tolist():
            stop = next((index for index, token in enumerate(generated) if token in self.eos_ids), None)
            kept = generated if stop is None else generated[:stop]
            records.append(
                {
                    "raw_text": self.tokenizer.decode(kept, skip_special_tokens=False),
                    "completion_tokens": len(kept) + (stop is not None),
                    "truncated": stop is None,
                    "seconds": round(seconds, 2),
                }
            )
        return records
