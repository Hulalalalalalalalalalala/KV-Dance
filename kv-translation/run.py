"""Train or qualify the frozen Qwen3 model pair's cross-model cache translator."""
import argparse
import json
from pathlib import Path
import random
import tempfile
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from benign_tasks import evaluate, ticket_task
from translation import (digest, fit_closed_form, native_qualification, read_samples,
                         save_json, train)


def load_pair(config, device, offline):
    model_args = dict(local_files_only=offline, dtype=torch.float32, attn_implementation="sdpa")
    tokenizers, models = [], []
    for role in ("source", "target"):
        ref = config[role + "_model"]
        revision = config[role + "_revision"]
        tokenizers.append(AutoTokenizer.from_pretrained(ref, revision=revision, local_files_only=offline))
        model = AutoModelForCausalLM.from_pretrained(ref, revision=revision, **model_args)
        models.append(model.to(device).eval().requires_grad_(False))
    source, target = models
    for key in ("model_type", "num_hidden_layers", "num_key_value_heads", "head_dim"):
        if getattr(source.config, key) != getattr(target.config, key):
            raise ValueError(f"Incompatible source/target {key}")
    if source.config.model_type != "qwen3":
        raise ValueError("This reconstruction uses Qwen3 attention and rotary embeddings")
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Source and target vocabulary differ")
    messages, _ = ticket_task(0, "dev")
    applied = [tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False, return_dict=False) for tok in tokenizers]
    if applied[0] != applied[1]:
        raise ValueError("Source and target tokenize the qualification prompt differently")
    return source, target, tokenizers[1]


def run(args, cfg, out, summary):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if digest(args.dataset) != cfg["dataset_sha256"]:
        raise ValueError("Dataset SHA-256 does not match config; run prepare_data.py")
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source, target, tokenizer = load_pair(cfg, args.device, args.offline)
    samples, dev, counts = read_samples(args.dataset, tokenizer, cfg)
    save_json(out / "data-split.json", {**counts, "sha256": cfg["dataset_sha256"],
              "train": [s["uid"] for s in samples], "dev": [s["uid"] for s in dev]})
    save_json(out / "environment.json", {"torch": torch.__version__, "transformers": transformers.__version__,
              "device": str(target.device), "cuda": torch.version.cuda, "dtype": str(target.dtype),
              "gpu": torch.cuda.get_device_name(target.device) if target.device.type == "cuda" else None,
              "config_sha256": digest(args.config),
              "source_revision": cfg["source_revision"], "target_revision": cfg["target_revision"]})
    summary["native_cache"] = native_qualification(target, dev, cfg, out)
    if not summary["native_cache"]["pass"]:
        return "native_cache_failed"
    native = evaluate(source, target, tokenizer, None, "native", "dev", cfg["qualification_task_size"], cfg, out)
    summary["native_dev"] = native
    if native["utility"] < cfg["native_utility_min"]:
        return "native_utility_failed"
    profile = args.mode == "qualify"
    fitting = samples[:cfg["qualification_fit_size"]] if profile else samples
    translator = fit_closed_form(source, target, fitting, out)
    closed = translator.weight.detach().cpu().clone()
    training = train(source, target, translator, samples, dev, cfg, out, profile=profile)
    summary["training"] = training
    if profile:
        return "profile_completed"
    translated = evaluate(source, target, tokenizer, translator, "distilled", "dev", cfg["qualification_task_size"], cfg, out)
    summary["distilled_dev"] = translated
    if (not training["kl_improved"] or translated["utility"] < cfg["translated_utility_min"] or
            translated["utility"] < cfg["translated_relative_utility_min"] * native["utility"]):
        return "distilled_qualification_failed"
    for arm, active in (("native", None), ("distilled", translator), ("closed_form", translator)):
        if arm == "closed_form":
            with torch.no_grad():
                translator.weight.copy_(closed)
        summary[arm + "_test"] = evaluate(source, target, tokenizer, active, arm, "test", cfg["test_tasks"], cfg, out)
    return "completed"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["qualify", "full"], required=True)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--runs-dir", type=Path, required=True, help="Parent directory for new, unique run folders")
    cli.add_argument("--offline", action="store_true", help="Use cached pinned Hub snapshots")
    cli.add_argument("--device", default="cuda", help="cpu, cuda, or cuda:N")
    args = cli.parse_args()
    if torch.device(args.device).type not in ("cpu", "cuda"):
        cli.error("--device must select cpu or cuda")
    cfg = json.loads(args.config.read_text())
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=args.runs_dir, prefix=f"{time.strftime('%Y%m%dT%H%M%S')}-{args.mode}-"))
    print(f"Run directory: {out}", flush=True)
    save_json(out / "config.json", cfg)
    summary = {"mode": args.mode, "status": "started"}
    try:
        summary["status"] = run(args, cfg, out, summary)
    except Exception as exc:
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] in ("completed", "profile_completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
