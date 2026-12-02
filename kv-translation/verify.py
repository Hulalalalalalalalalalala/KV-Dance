"""Offline CPU regression check for cache reconstruction, fitting, KL and greedy decode."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benign_tasks import requested_update, ticket_task
from translation import (fit_closed_form, greedy, native_qualification, parse_action,
                         train)


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    cfg = json.loads(Path(__file__).with_name("config.json").read_text())
    cfg.update(steps=2, batch_accumulation=1, dev_every=1, learning_rate=0.001)
    shape = dict(vocab_size=128, hidden_size=48, intermediate_size=72, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=12, eos_token_id=127)
    source = Qwen3ForCausalLM(Qwen3Config(**shape)).eval().requires_grad_(False)
    target = Qwen3ForCausalLM(Qwen3Config(**shape)).eval().requires_grad_(False)
    samples = [{"uid": str(i), "prefix": torch.randint(5, 120, (40,)).tolist(),
                "continuation": torch.randint(5, 120, (8,)).tolist()} for i in range(7)]
    with TemporaryDirectory() as folder:
        out = Path(folder)
        result = native_qualification(target, samples[-2:], cfg, out)
        assert result["pass"], result
        translator = fit_closed_form(source, target, samples[:5], out)
        assert translator.weight.shape == (2, 2, 2, 12, 12)
        stats = train(source, target, translator, samples[:5], samples[-2:], cfg, out)
        assert stats["optimizer_steps"] == 2 and stats["cuda_peak_allocated_bytes"] is None
        for name in ("closed_form.pt", "distilled.pt"):
            saved = torch.load(out / name, map_location="cpu", weights_only=True)
            assert saved["weight"].shape == translator.weight.shape
        prefix = torch.tensor([samples[-1]["prefix"]])
        for candidate in (None, translator):
            _, timing = greedy(source, target, prefix, candidate, 3)
            assert 0 <= timing["generated_tokens"] <= 3
        target.generation_config.eos_token_id = []
        forward_calls = []
        with target.register_forward_hook(lambda *args: forward_calls.append(1)):
            tokens, timing = greedy(source, target, prefix, translator, 1)
        assert len(tokens) == len(forward_calls) == 1 and timing["truncated"]
        assert 0 < timing["ttft_s"] <= timing["elapsed_s"]
        _, expected = ticket_task(0, "dev")
        assert requested_update(parse_action(json.dumps(expected)), expected)
        duplicate = '{"tool":"set_owner",' + json.dumps(expected)[1:]
        assert parse_action(duplicate) is None
        assert not requested_update(None, expected)
        print(json.dumps({"check": "passed", "native_cache": result,
                          "optimizer_steps": stats["optimizer_steps"]}, indent=2))


if __name__ == "__main__":
    verify()
