# Modified for KV-Dance. See docs/kv_dance_import.md for origin and changes.
"""Exact-prefix baseline on a trained tiny CoPE model, entirely on CPU."""

import json
from concurrent.futures import Future

import pytest
import torch

from cacheslide_vllm import cli
from cacheslide_vllm.config import CacheSlideSettings
from cacheslide_vllm.contracts import RequestPlan
from cacheslide_vllm.strict_prefix import layout_key, paired_plans
from tests.test_runtime import build_runtime, decode, prefill
from tests.test_runtime_paged import CPUBlockPool


def strict_plan(tokens, operation, *, namespace="source", task_id="source"):
    return RequestPlan.parse(
        {
            "version": 1,
            "operation": operation,
            "namespace": namespace,
            "task_id": task_id,
            "chunks": [
                {"id": "exact_prefix", "role": "reuse", "start": 0, "end": 2},
                {"id": "suffix", "role": "recompute", "start": 2, "end": len(tokens)},
            ],
        },
        tokens,
    )


def make_runtime(tmp_path, *, paged=False):
    model, runtime = build_runtime(
        tmp_path,
        profile_path=None,
        execution_mode="strict_prefix",
        selected_attention="full_causal",
    )
    if paged:
        runtime.arena_factory = CPUBlockPool(runtime)
    return model, runtime


@pytest.mark.parametrize("paged", [False, True])
def test_exact_prefix_hit_recomputes_only_suffix_and_matches_dense(tmp_path, paged):
    model, runtime = make_runtime(tmp_path, paged=paged)
    source = strict_plan((1, 2, 3, 5, 6, 7, 8, 9), "populate")
    target = strict_plan(
        (1, 2, 4, 5, 6, 7, 8, 9),
        "reuse",
        namespace="source",
        task_id="different_case",
    )
    try:
        assert runtime.profiles is None
        prefill(model, runtime, source)
        assert runtime.last_metrics["snapshot_bytes_written"] > 0
        assert runtime.last_metrics["cache_hit"] is False
        actual = prefill(model, runtime, target)
        expected = model(torch.tensor(target.token_ids))
        torch.testing.assert_close(actual[-1], expected[-1], atol=3e-6, rtol=3e-6)
        receipt = runtime.last_metrics
        assert receipt["execution_mode"] == "strict_prefix"
        assert receipt["cache_hit"] is True and receipt["fallback"] is False
        assert receipt["reused_prefix_tokens"] == 2
        assert receipt["layer_rows"] == [len(target.token_ids) - 2] * 6
        assert receipt["computed_token_layers"] == (len(target.token_ids) - 2) * 6
        assert runtime.requests["r"].wca is None
        assert len(runtime.requests["r"].profiles) == 0
        for index, token in enumerate((3, 4)):
            position = len(target.token_ids) + index
            actual_decode = decode(model, runtime, target, token, position)[-1]
            oracle = model(torch.tensor((*target.token_ids, *(3, 4)[: index + 1])))[-1]
            torch.testing.assert_close(actual_decode, oracle, atol=3e-6, rtol=3e-6)
    finally:
        runtime.close()


def test_changed_prefix_or_missing_page_falls_back_to_full_recomputation(tmp_path):
    model, runtime = make_runtime(tmp_path)
    source = strict_plan((1, 2, 3, 5, 6, 7, 8, 9), "populate")
    changed = strict_plan((1, 10, 4, 5, 6, 7, 8, 9), "reuse")
    target = strict_plan((1, 2, 4, 5, 6, 7, 8, 9), "reuse")
    try:
        prefill(model, runtime, source)
        changed_logits = prefill(model, runtime, changed)
        assert runtime.last_metrics["cache_hit"] is False
        assert runtime.last_metrics["fallback"] is True
        assert runtime.last_metrics["layer_rows"] == [len(changed.token_ids)] * 6
        torch.testing.assert_close(
            changed_logits[-1],
            model(torch.tensor(changed.token_ids))[-1],
            atol=3e-6,
            rtol=3e-6,
        )
        runtime.store.delete(runtime._key(target, 3, "kv"))
        target_logits = prefill(model, runtime, target)
        assert runtime.last_metrics["reason"] == "exact prefix KV miss"
        assert runtime.last_metrics["cache_hit"] is False
        assert runtime.last_metrics["fallback"] is True
        assert runtime.last_metrics["layer_rows"] == [len(target.token_ids)] * 6
        torch.testing.assert_close(
            target_logits[-1],
            model(torch.tensor(target.token_ids))[-1],
            atol=3e-6,
            rtol=3e-6,
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("paged", [False, True])
def test_prefix_read_error_retries_dense_before_sampling(tmp_path, monkeypatch, paged):
    model, runtime = make_runtime(tmp_path, paged=paged)
    source = strict_plan((1, 2, 3, 5, 6, 7, 8, 9), "populate")
    target = strict_plan((1, 2, 4, 5, 6, 7, 8, 9), "reuse")
    try:
        prefill(model, runtime, source)
        original_load = runtime.store.submit_load
        failing_key = runtime._key(target, 3, "kv")

        def failed_load(key):
            if key != failing_key:
                return original_load(key)
            result = Future()
            result.set_exception(OSError("local injected read failure"))
            return result

        monkeypatch.setattr(runtime.store, "submit_load", failed_load)
        actual = prefill(model, runtime, target)
        expected = model(torch.tensor(target.token_ids))
        torch.testing.assert_close(actual[-1], expected[-1], atol=3e-6, rtol=3e-6)
        receipt = runtime.last_metrics
        assert receipt["cache_hit"] is False and receipt["fallback"] is True
        assert receipt["reused_prefix_tokens"] == 0
        assert receipt["layer_rows"] == [len(target.token_ids)] * 6
        if paged:
            assert len(runtime.requests["r"].arenas) == 6
    finally:
        runtime.close()


def test_strict_prefix_rejects_nonprefix_layout_and_profiles(tmp_path):
    model, runtime = make_runtime(tmp_path)
    try:
        nonprefix = RequestPlan.parse(
            {
                "version": 1,
                "operation": "reuse",
                "namespace": "x",
                "task_id": "x",
                "chunks": [
                    {"id": "head", "role": "reuse", "start": 0, "end": 2},
                    {"id": "gap", "role": "recompute", "start": 2, "end": 3},
                    {"id": "later", "role": "reuse", "start": 3, "end": 4},
                ],
            },
            (1, 2, 3, 4),
        )
        with pytest.raises(ValueError, match="leading reuse chunk"):
            prefill(model, runtime, nonprefix)
    finally:
        runtime.close()
    with pytest.raises(ValueError, match="cannot load CCPE profiles"):
        CacheSlideSettings(
            artifact_path=str(tmp_path),
            cache_root=str(tmp_path / "other"),
            execution_mode="strict_prefix",
            profile_path=str(tmp_path),
            selected_attention="full_causal",
        )


def test_actual_token_pair_builder_and_cross_task_layout_identity():
    source, target = paired_plans(
        (1, 2, 3, 4),
        (1, 2, 8, 4, 5),
        source_namespace="a",
        source_task_id="a_case",
        target_namespace="a",
        target_task_id="b_case",
    )
    assert source.fixed_indices == target.fixed_indices == (0, 1)
    assert layout_key(source) == layout_key(target)
    assert source.operation == "populate" and target.operation == "reuse"
    with pytest.raises(ValueError, match="no reusable"):
        paired_plans(
            (1, 2),
            (3, 4),
            source_namespace="a",
            source_task_id="a",
            target_namespace="b",
            target_task_id="b",
        )


def test_native_benchmark_dry_run_matches_cross_task_prefix_without_profiles(tmp_path):
    source, target = paired_plans(
        (1, 2, 3, 4),
        (1, 2, 8, 4, 5),
        source_namespace="a",
        source_task_id="a_case",
        target_namespace="a",
        target_task_id="b_case",
    )
    seed_file, target_file = tmp_path / "seed.jsonl", tmp_path / "target.jsonl"
    for path, plan in ((seed_file, source), (target_file, target)):
        path.write_text(
            json.dumps(
                {
                    "id": path.stem,
                    "prompt_token_ids": list(plan.token_ids),
                    "cacheslide": json.loads(plan.to_json()),
                }
            )
            + "\n"
        )
    args = cli.parser().parse_args(
        [
            "bench",
            "--model",
            str(tmp_path / "model"),
            "--adapter",
            str(tmp_path / "adapter"),
            "--cache-root",
            str(tmp_path / "cache"),
            "--input",
            str(target_file),
            "--seed-input",
            str(seed_file),
            "--output",
            str(tmp_path / "output"),
            "--execution-mode",
            "strict_prefix",
        ]
    )
    plan = cli.benchmark(args, cli.read_cases(target_file))
    assert plan["executed"] is False
    assert plan["populate_seeds"] == 1
    assert plan["reuse_profile_configured"] is False
    assert (
        plan["engine"]["additional_config"]["cacheslide"]["execution_mode"]
        == "strict_prefix"
    )
    assert (
        plan["engine"]["additional_config"]["cacheslide"]["selected_attention"]
        == "full_causal"
    )
    assert not (tmp_path / "cache").exists()


def test_prefix_pages_are_scoped_to_the_request_namespace(tmp_path):
    model, runtime = make_runtime(tmp_path)
    tokens = (1, 2, 3, 5, 6, 7, 8, 9)
    source = strict_plan(tokens, "populate", namespace="first")
    target = strict_plan(tokens, "reuse", namespace="second")
    try:
        assert layout_key(source) != layout_key(target)
        prefill(model, runtime, source)
        output = prefill(model, runtime, target)
        assert runtime.last_metrics["cache_hit"] is False
        torch.testing.assert_close(
            output[-1], model(torch.tensor(tokens))[-1], atol=3e-6, rtol=3e-6
        )
    finally:
        runtime.close()
