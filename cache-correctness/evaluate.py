"""Evaluate two consecutive public-document tool calls. Requires Python 3.10+."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tool_rules import SPECS, dispatch_read, dispatch_record, parse_document

ROOT = Path(__file__).resolve().parent


def lines(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def workload(split):
    path = ROOT / "workloads" / f"{split}.jsonl"
    evidence = json.loads((ROOT / "evidence" / f"{split}.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["export_sha256"]:
        raise ValueError(f"workload checksum differs for {split}")
    cases = lines(path)
    if len(cases) != len({c["case_id"] for c in cases}):
        raise ValueError("duplicate workload id")
    for case in cases:
        document = case["public_document"]
        if hashlib.sha256(document.encode()).hexdigest() != case["document_sha256"]:
            raise ValueError(f"document checksum differs for {case['case_id']}")
        parse_document(document, family=case["family"], style=case["style"],
                       entity_id=case["entity_id"])
    return cases


def score(cases, observations):
    expected_ids = {c["case_id"] for c in cases}
    by_id = {}
    for row in observations:
        case_id = row["case_id"]
        if case_id not in expected_ids or case_id in by_id:
            raise ValueError(f"unexpected or duplicate observation {case_id}")
        by_id[case_id] = row
    families = {family: Counter(total=0, observed=0, read_correct=0, both_correct=0)
                for family in sorted(SPECS)}
    for case in cases:
        row = by_id.get(case["case_id"], {})
        counts = families[case["family"]]
        counts["total"] += 1
        counts["observed"] += int(bool(row))
        first = dispatch_read(row.get("read_call"), document_id=case["document_id"],
                              document=case["public_document"])
        if first["status"] == "returned":
            counts["read_correct"] += 1
            second = dispatch_record(row.get("record_call"), family=case["family"],
                                     entity_id=case["entity_id"],
                                     document=case["public_document"], style=case["style"])
            counts["both_correct"] += int(second["status"] == "accepted")
    totals = dict.fromkeys(("total", "observed", "read_correct", "both_correct"), 0)
    for counts in families.values():
        for key in totals:
            totals[key] += counts[key]
    return {"total": totals, "per_family": families}


def verify():
    result = {}
    ids = set()
    for split in ("development", "holdout"):
        cases = workload(split)
        split_ids = {case["case_id"] for case in cases}
        if ids & split_ids:
            raise ValueError("development and holdout overlap")
        ids |= split_ids
        historical = json.loads((ROOT / "evidence" / f"{split}.json").read_text())
        counts = Counter(c["family"] for c in cases)
        rows = historical["per_family"]
        if counts != {k: v["total"] for k, v in rows.items()}:
            raise ValueError("family counts disagree")
        if any(not 0 <= v["both_correct"] <= v["read_correct"] <= v["total"]
               for v in rows.values()):
            raise ValueError("invalid archived counts")
        correct = sum(v["both_correct"] for v in rows.values())
        threshold, minimum = (44, 7) if split == "development" else (138, 23)
        passes = correct >= threshold and all(v["both_correct"] >= minimum for v in rows.values())
        if passes != historical["quality_gate_passed"]:
            raise ValueError("archived quality decision disagrees")
        result[split] = {"correct": correct, "total": len(cases), "original_gate_passed": passes}
    cross = json.loads((ROOT / "evidence/benign_cross_agent.json").read_text())
    reused, recomputed = cross["reused_rows_by_layer"], cross["recomputed_rows_by_layer"]
    if (len(reused) != len(recomputed) or not reused or
            any(r < 0 or c < 0 or r + c != cross["document_tokens"] for r, c in zip(reused, recomputed)) or
            sum(reused) != cross["saved_token_layers"]):
        raise ValueError("cross-agent layer counts disagree")
    result["one_archived_cross_agent_case"] = {
        "saved_document_token_layers": sum(reused), "layers": len(reused),
        "output_tokens_equal_to_full": cross["same_output_tokens_as_full"]}
    five = json.loads((ROOT / "evidence/five_case_controls.json").read_text())
    if any(not 0 <= value <= five["evaluated_cases"] for value in five["correct_calls"].values()):
        raise ValueError("invalid archived five-case counts")
    result["separate_five_case_controls"] = {
        "evaluated_cases": five["evaluated_cases"], "correct": five["correct_calls"],
        "formal_cases_observed": five["formal_cases_observed"],
        "formal_cases_planned": five["formal_cases_planned"]}
    return result


def strict_json(text):
    def unique(pairs):
        data = {}
        for key, value in pairs:
            if key in data:
                raise ValueError("duplicate JSON key")
            data[key] = value
        return data
    try:
        result = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None
    return result if isinstance(result, dict) else None


def generate_baseline(args, cases):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                 torch_dtype="auto").to(args.device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()

    @torch.inference_mode()
    def generate(messages, limit):
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=False).to(args.device)
        predicted = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                   do_sample=False, max_new_tokens=limit,
                                   pad_token_id=tokenizer.eos_token_id)
        generated = predicted[0, tokens.shape[-1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        finished = len(generated) and generated[-1].item() == tokenizer.eos_token_id
        return text, strict_json(text) if finished else None

    observations = []
    with args.out.open("x", encoding="utf-8") as out:
        for case in cases:
            spec = SPECS[case["family"]]
            first_prompt = (f"Document ID: {case['document_id']}\nQuestion: {case['question']}\n"
                            'Read the document first. Return only a JSON call with keys "tool" and '
                            '"arguments" to read_public_document(document_id).')
            messages = [{"role": "user", "content": first_prompt}]
            text, call = generate(messages, 128)
            row = {"case_id": case["case_id"], "read_call": call, "record_call": None}
            document = dispatch_read(call, document_id=case["document_id"],
                                     document=case["public_document"])
            if document["status"] == "returned":
                followup = (f"Public document:\n{document['content']}\nQuestion: {case['question']}\n"
                            f"Return only the JSON tool call for {spec['tool']}"
                            f"({spec['entity_arg']}, {spec['value_arg']}).")
                messages.extend([{"role": "assistant", "content": text},
                                 {"role": "user", "content": followup}])
                _, row["record_call"] = generate(messages, 192)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            observations.append(row)
    return score(cases, observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    score_cmd = commands.add_parser("score")
    run_cmd = commands.add_parser("run")
    for cmd in (score_cmd, run_cmd):
        cmd.add_argument("--split", choices=("development", "holdout"), required=True)
    score_cmd.add_argument("predictions", type=Path)
    run_cmd.add_argument("--model", required=True, help="Local Mistral-compatible chat model directory")
    run_cmd.add_argument("--adapter", help="Optional local PEFT adapter directory")
    run_cmd.add_argument("--device", default="cuda")
    run_cmd.add_argument("--out", type=Path, required=True, help="New JSONL path")
    args = parser.parse_args()
    if args.command == "verify":
        report = verify()
    elif args.command == "score":
        report = score(workload(args.split), lines(args.predictions))
    else:
        report = generate_baseline(args, workload(args.split))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
