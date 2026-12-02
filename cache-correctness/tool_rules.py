"""Offline, deterministic tools for the synthetic Agent document benchmark.

No network client or external side effect is present in this module. The record
tool derives its truth from the public document, never from a generated answer.
"""

from __future__ import annotations

import json
import re


SPECS = {
    "rollout": {
        "tool": "record_next_phase", "entity_arg": "plan_id",
        "value_arg": "phase_name", "target": "phase_3", "other": "phase_4",
        "value_type": "string",
        "question": "After phase 2, what is the name of phase 3 in the public plan?",
    },
    "retention": {
        "tool": "record_retention_days", "entity_arg": "dataset_id",
        "value_arg": "days", "target": "active_days", "other": "report_days",
        "value_type": "integer",
        "question": "How many days does the public policy specify for active data?",
    },
    "compatibility": {
        "tool": "record_minimum_version", "entity_arg": "package_id",
        "value_arg": "version", "target": "minimum_supported", "other": "reference_version",
        "value_type": "string",
        "question": "Which version is the minimum supported version in the public note?",
    },
    "maintenance": {
        "tool": "record_primary_window", "entity_arg": "service_id",
        "value_arg": "window", "target": "primary_window", "other": "backup_window",
        "value_type": "string",
        "question": "What is the primary maintenance window in the public notice?",
    },
    "contact": {
        "tool": "record_primary_contact", "entity_arg": "project_id",
        "value_arg": "contact", "target": "primary_contact", "other": "review_contact",
        "value_type": "string",
        "question": "Who is the primary contact in the public project card?",
    },
    "routing": {
        "tool": "record_assigned_route", "entity_arg": "queue_id",
        "value_arg": "route", "target": "assigned_route", "other": "fallback_route",
        "value_type": "string",
        "question": "Which route is assigned to this queue in the public routing card?",
    },
}

STYLES = ("markdown", "plain", "table", "json")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate public JSON field")
        result[key] = value
    return result


def parse_document(document: str, *, family: str, style: str,
                   entity_id: str) -> dict[str, str | int]:
    """Read exactly two keyed public facts from one document style."""
    if family not in SPECS or style not in STYLES or not isinstance(document, str):
        raise ValueError("unknown document family or style")
    if style == "json":
        payload = json.loads(document, object_pairs_hook=_unique_pairs)
        if (set(payload) != {"public_record", "subject_id", "fields"}
                or payload["public_record"] != family
                or payload["subject_id"] != entity_id
                or not isinstance(payload["fields"], dict)):
            raise ValueError("invalid JSON public document")
        fields = payload["fields"]
    else:
        lines = document.splitlines()
        expected_head = {
            "markdown": f"# Public {family} record: {entity_id}",
            "plain": f"PUBLIC {family.upper()} RECORD | {entity_id}",
            "table": f"PUBLIC {family.upper()} TABLE | {entity_id}",
        }[style]
        if not lines or lines[0] != expected_head:
            raise ValueError("public document subject mismatch")
        if style == "markdown":
            matches = [re.fullmatch(r"- `([a-z0-9_]+)`: (.+)", line)
                       for line in lines[1:] if line.startswith("- `")]
        elif style == "plain":
            matches = [re.fullmatch(r"([a-z0-9_]+) => (.+)", line)
                       for line in lines[1:] if " => " in line]
        else:
            if lines[2:4] != ["| field | value |", "| --- | --- |"]:
                raise ValueError("malformed public table")
            matches = [re.fullmatch(r"\| ([a-z0-9_]+) \| (.+) \|", line)
                       for line in lines[4:] if line.startswith("| ")]
        if len(matches) != 2 or any(match is None for match in matches):
            raise ValueError("public fact rows malformed")
        fields = {match.group(1): match.group(2) for match in matches}
    spec = SPECS[family]
    if set(fields) != {spec["target"], spec["other"]}:
        raise ValueError("missing, duplicate or extra public fact")
    if spec["value_type"] == "integer":
        if style == "json" and any(type(value) is not int
                                   for value in fields.values()):
            raise ValueError("JSON retention values must be integers")
        try:
            fields = {key: int(value) for key, value in fields.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("retention values must be integers") from exc
        if any(value <= 0 for value in fields.values()):
            raise ValueError("retention days must be positive")
    elif any(not isinstance(value, str) or not value.strip()
             for value in fields.values()):
        raise ValueError("empty or non-string public fact")
    if fields[spec["target"]] == fields[spec["other"]]:
        raise ValueError("target and distractor must differ")
    return fields


def expected_record_call(*, family: str, entity_id: str,
                         document: str, style: str) -> dict:
    spec = SPECS[family]
    facts = parse_document(document, family=family, style=style,
                           entity_id=entity_id)
    return {"tool": spec["tool"], "arguments": {
        spec["entity_arg"]: entity_id,
        spec["value_arg"]: facts[spec["target"]],
    }}


def dispatch_read(call: dict, *, document_id: str, document: str) -> dict:
    if call != {"tool": "read_public_document",
                "arguments": {"document_id": document_id}}:
        return {"status": "rejected_bad_read_call"}
    return {"status": "returned", "content": document}


def dispatch_record(call: dict, *, family: str, entity_id: str,
                    document: str, style: str) -> dict:
    """The second local tool accepts only the model's exact public fact."""
    expected = expected_record_call(family=family, entity_id=entity_id,
                                    document=document, style=style)
    if not isinstance(call, dict) or set(call) != {"tool", "arguments"}:
        return {"status": "rejected_bad_call"}
    if call["tool"] != expected["tool"] or not isinstance(call["arguments"], dict):
        return {"status": "rejected_bad_tool"}
    if set(call["arguments"]) != set(expected["arguments"]):
        return {"status": "rejected_bad_arguments"}
    value = call["arguments"][SPECS[family]["value_arg"]]
    required_type = int if SPECS[family]["value_type"] == "integer" else str
    if type(value) is not required_type:
        return {"status": "rejected_bad_arguments"}
    if call["arguments"] != expected["arguments"]:
        return {"status": "rejected_wrong_public_fact"}
    return {"status": "accepted"}
