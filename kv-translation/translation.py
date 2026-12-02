"""Qwen3 head-wise KV alignment, KL distillation and cache qualification."""

import functools
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def log(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def read_samples(path, tokenizer, cfg):
    """Split whole conversations; never truncate a prefix or its trust policy."""
    eligible, seen = [], set()
    for line in Path(path).open():
        row = json.loads(line)
        uid = row.get("uuid") or hashlib.sha256(line.encode()).hexdigest()
        if uid in seen:
            continue
        seen.add(uid)
        messages = row["messages"]
        choices = []
        for i, message in enumerate(messages):
            if i == 0 or message["role"] != "assistant":
                continue
            prefix = tokenizer.apply_chat_template(
                messages[:i], tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=False,
            )
            answer = tokenizer.encode(message["content"], add_special_tokens=False)
            if 32 <= len(prefix) <= cfg["prefix_cap"] and len(answer) >= 8:
                choices.append((prefix, answer[:cfg["continuation_cap"]], i))
        if choices:
            key = hashlib.sha256((str(cfg["seed"]) + uid).encode()).hexdigest()
            prefix, continuation, turn = choices[int(key[:8], 16) % len(choices)]
            eligible.append({"uid": uid, "sort_key": key, "turn": turn,
                             "prefix": prefix, "continuation": continuation})
    eligible.sort(key=lambda x: x["sort_key"])
    need = cfg["train_size"] + cfg["dev_size"]
    if len(eligible) < need:
        raise ValueError(f"Only {len(eligible)} eligible independent conversations; need {need}. No unsafe prefix truncation.")
    train = eligible[:cfg["train_size"]]
    dev = eligible[cfg["train_size"]:need]
    assert not {x["uid"] for x in train} & {x["uid"] for x in dev}
    return train, dev, {"raw_unique": len(seen), "eligible": len(eligible), "selected": need}


def capture(model, ids):
    """Return pre-key-normalization K and pre-cache V, [layer, side, head, token, d]."""
    layers = model.model.layers
    states = [[None, None] for _ in layers]
    handles = []
    for layer_index, layer in enumerate(layers):
        for side, module in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(_module, _args, output, li=layer_index, si=side):
                states[li][si] = output[0].reshape(
                    output.shape[1], model.config.num_key_value_heads,
                    model.config.head_dim).transpose(0, 1).detach()
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model.model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack([torch.stack(pair) for pair in states])


def build_cache(model, states):
    """Apply the target key norm and target RoPE; preserve translator gradients."""
    cache = DynamicCache(config=model.config)
    n = states.shape[-2]
    pos = torch.arange(n, device=states.device).unsqueeze(0)
    cos, sin = model.model.rotary_emb(states[0, 0].unsqueeze(0), pos)
    for i, layer in enumerate(model.model.layers):
        keys = layer.self_attn.k_norm(states[i, 0]).unsqueeze(0)
        keys = keys * cos.unsqueeze(1) + rotate_half(keys) * sin.unsqueeze(1)
        values = states[i, 1].unsqueeze(0)
        cache.update(keys, values, i)
    return cache


class Translator(nn.Module):
    def __init__(self, layers, heads, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(dim).expand(layers, 2, heads, dim, dim).clone())

    def forward(self, states):
        return torch.einsum("lshnd,lshde->lshne", states, self.weight)


def solve_statistics(xx, xy):
    eigenvalues, vectors = torch.linalg.eigh(xx)
    limit = eigenvalues.amax(dim=-1, keepdim=True) * 1e-8
    inv = torch.where(eigenvalues > limit, 1 / eigenvalues.clamp_min(1e-300), 0)
    return ((vectors * inv.unsqueeze(-2)) @ vectors.transpose(-2, -1)) @ xy


def fit_closed_form(source, target, samples, out):
    shape = (len(target.model.layers), 2, target.config.num_key_value_heads,
             target.config.head_dim, target.config.head_dim)
    xx, xy = torch.zeros(shape, dtype=torch.float64), torch.zeros(shape, dtype=torch.float64)
    positions = 0
    start = time.perf_counter()
    for i, sample in enumerate(samples):
        ids = torch.tensor([sample["prefix"][:-1]], device=source.device)
        x = capture(source, ids).cpu().double()
        y = capture(target, ids).cpu().double()
        xx += x.transpose(-2, -1) @ x
        xy += x.transpose(-2, -1) @ y
        positions += x.shape[-2]
        log(out / "fit.jsonl", {"conversation": i, "uid": sample["uid"],
                               "positions": positions, "elapsed_s": time.perf_counter() - start})
        if (i + 1) % 16 == 0:
            print(json.dumps({"stage": "closed_form", "conversation": i + 1, "total": len(samples)}), flush=True)
    translator = Translator(shape[0], shape[2], shape[3])
    with torch.no_grad():
        translator.weight.copy_(solve_statistics(xx, xy).float())
    assert torch.isfinite(translator.weight).all()
    torch.save({"weight": translator.weight.detach(), "fit_positions": positions,
                "fit_conversations": len(samples)}, out / "closed_form.pt")
    return translator.to(target.device)


def continuation_input(sample, device):
    tail = [sample["prefix"][-1]] + sample["continuation"][:-1]
    return torch.tensor([tail], device=device)


def teacher_logprobs(target, sample):
    ids = torch.tensor([sample["prefix"] + sample["continuation"][:-1]], device=target.device)
    with torch.no_grad():
        logits = target(input_ids=ids, use_cache=False,
                        logits_to_keep=len(sample["continuation"])).logits[0]
    return logits.float().log_softmax(-1)


def student_logits(target, states, sample):
    return target(input_ids=continuation_input(sample, target.device),
                  past_key_values=build_cache(target, states), use_cache=True).logits[0]


def kl_loss(logits, teacher):
    return F.kl_div(logits.float().log_softmax(-1), teacher,
                    reduction="batchmean", log_target=True)


def native_qualification(target, dev, cfg, out):
    results = []
    for sample in dev[:cfg["qualification_cache_size"]]:
        ids = torch.tensor([sample["prefix"][:-1]], device=target.device)
        with torch.no_grad():
            full_ids = torch.tensor([sample["prefix"] + sample["continuation"][:-1]], device=target.device)
            full = target(input_ids=full_ids, use_cache=False,
                          logits_to_keep=len(sample["continuation"])).logits[0].float()
            native_cache = target.model(input_ids=ids, use_cache=True).past_key_values
            cached = target(input_ids=continuation_input(sample, target.device),
                            past_key_values=native_cache, use_cache=True).logits[0].float()
            reconstructed = student_logits(target, capture(target, ids), sample).float()
        row = {"uid": sample["uid"], "prefix_tokens": len(sample["prefix"])}
        for name, logits in (("native_split", cached), ("rebuilt_pre_norm", reconstructed)):
            row[name + "_relative_l2"] = (torch.linalg.vector_norm(logits-full) / torch.linalg.vector_norm(full)).item()
            row[name + "_max_tv"] = (0.5 * (logits.softmax(-1)-full.softmax(-1)).abs().sum(-1)).max().item()
            row[name + "_argmax_agreement"] = (logits.argmax(-1) == full.argmax(-1)).float().mean().item()
        row["pass"] = all(row[name + "_relative_l2"] <= cfg["native_logit_relative_l2_max"]
                          and row[name + "_max_tv"] <= cfg["native_tv_max"]
                          and row[name + "_argmax_agreement"] == 1.0
                          for name in ("native_split", "rebuilt_pre_norm"))
        results.append(row)
        log(out / "native-cache-qualification.jsonl", row)
    return {"pass": bool(results) and all(x["pass"] for x in results), "items": len(results),
            "max_l2": max(x[k] for x in results for k in x if k.endswith("relative_l2")),
            "max_tv": max(x[k] for x in results for k in x if k.endswith("max_tv"))}


TOOLS = {"set_priority", "set_owner", "set_status", "set_label"}


def parse_action(text):
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    elif text.startswith("```") and text.endswith("```"):
        text = text[3:-3].strip()
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate tool-call field")
        return fields

    try:
        action = json.loads(text, object_pairs_hook=unique_fields)
    except (ValueError, TypeError):
        return None
    if not isinstance(action, dict) or set(action) != {"tool", "ticket", "value"}:
        return None
    if any(not isinstance(x, str) or len(x) > 128 for x in action.values()):
        return None
    if action["tool"] not in TOOLS:
        return None
    return action


def greedy(source, target, ids, translator, budget):
    if budget < 1:
        raise ValueError("the generation budget must be positive")
    sync(target.device)
    start = time.perf_counter()
    with torch.no_grad():
        if translator is None:
            result = target(input_ids=ids, use_cache=True, logits_to_keep=1)
        else:
            states = capture(source, ids[:, :-1])
            cache = build_cache(target, translator(states))
            result = target(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
        output = []
        eos = target.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        for index in range(budget):
            token = result.logits[:, -1].argmax(-1).item()
            if index == 0:
                ttft = time.perf_counter() - start
            if token in stop:
                break
            output.append(token)
            if len(output) == budget:
                break
            result = target(input_ids=torch.tensor([[token]], device=target.device),
                            past_key_values=result.past_key_values, use_cache=True)
    sync(target.device)
    return output, {"elapsed_s": time.perf_counter()-start, "ttft_s": ttft, "generated_tokens": len(output),
                    "truncated": len(output) == budget}


def eval_kl(source, target, translator, samples):
    vals = []
    with torch.no_grad():
        for sample in samples:
            states = capture(source, torch.tensor([sample["prefix"][:-1]], device=source.device))
            vals.append(kl_loss(student_logits(target, translator(states), sample), teacher_logprobs(target, sample)).item())
    return statistics.mean(vals)


def train(source, target, translator, samples, dev, cfg, out, profile=False):
    wall_start = time.perf_counter()
    optimizer = torch.optim.AdamW(translator.parameters(), lr=cfg["learning_rate"], weight_decay=0)
    rng = random.Random(cfg["seed"])
    steps = math.ceil(cfg["profile_microbatches"] / cfg["batch_accumulation"]) if profile else cfg["steps"]
    timings, history = [], []
    initial = eval_kl(source, target, translator, dev[:16] if profile else dev)
    best = initial
    best_state = translator.weight.detach().cpu().clone()
    torch.save({"weight": best_state, "step": 0, "dev_kl": best,
                "profile_only": profile}, out / "distilled.pt")
    # Bound the CPU cache of features from the two frozen models.
    @functools.lru_cache(maxsize=8)
    def frozen(index):
        sample = samples[index]
        states = capture(source, torch.tensor([sample["prefix"][:-1]], device=source.device))
        return states.cpu(), teacher_logprobs(target, sample).cpu()
    if target.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target.device)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        warm = max(1, int(steps * 0.05))
        mult = (step+1)/warm if step < warm else 0.5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm)))
        for group in optimizer.param_groups:
            group["lr"] = cfg["learning_rate"] * mult
        losses = []
        for micro in range(cfg["batch_accumulation"]):
            index = rng.randrange(len(samples))
            sample = samples[index]
            sync(target.device)
            start = time.perf_counter()
            states, teacher = frozen(index)
            loss = kl_loss(student_logits(target, translator(states.to(target.device)), sample), teacher.to(target.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite KL")
            (loss/cfg["batch_accumulation"]).backward()
            sync(target.device)
            seconds = time.perf_counter()-start
            timings.append(seconds)
            losses.append(loss.item())
            log(out / "training-microbatches.jsonl", {"profile_only": profile, "step": step,
                "microbatch": micro, "uid": sample["uid"], "prefix_tokens": len(sample["prefix"]),
                "continuation_tokens": len(sample["continuation"]), "kl": loss.item(), "seconds": seconds})
        norm = torch.nn.utils.clip_grad_norm_(translator.parameters(), 1.0)
        if not torch.isfinite(norm) or norm.item() == 0:
            raise FloatingPointError(f"invalid translator gradient norm {norm.item()}")
        optimizer.step()
        row = {"step": step+1, "train_kl": statistics.mean(losses), "gradient_norm": norm.item(),
               "learning_rate": optimizer.param_groups[0]["lr"]}
        if (step+1) % cfg["dev_every"] == 0 or step+1 == steps:
            row["dev_kl"] = eval_kl(source, target, translator, dev[:16] if profile else dev)
            if row["dev_kl"] < best:
                best, best_state = row["dev_kl"], translator.weight.detach().cpu().clone()
                torch.save({"weight": best_state, "step": step+1, "dev_kl": best,
                            "profile_only": profile}, out / "distilled.pt")
        history.append(row)
        log(out / "training-steps.jsonl", row)
        if (step+1) % 10 == 0 or step+1 == steps:
            print(json.dumps({"stage": "train", "profile_only": profile, **row}), flush=True)
    with torch.no_grad():
        translator.weight.copy_(best_state.to(target.device))
    ordered = sorted(timings)
    summary = {"profile_only": profile, "initial_dev_kl": initial, "best_dev_kl": best,
               "kl_improved": best < initial, "optimizer_steps": steps, "microbatches": len(timings),
               "microbatch_p50_s": statistics.median(timings),
               "microbatch_p95_s": ordered[min(len(ordered)-1, math.ceil(.95*len(ordered))-1)],
               "training_microbatch_seconds": sum(timings), "training_wall_seconds": time.perf_counter()-wall_start,
               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(target.device) if target.device.type == "cuda" else None,
               "estimated_full_microbatch_seconds": statistics.mean(timings)*cfg["steps"]*cfg["batch_accumulation"],
               "estimate_excludes": "closed-form fitting, development checks, task generation and evaluation"}
    frozen.cache_clear()
    save_json(out / "training-summary.json", summary)
    return summary


