# Modified for KV-Dance. See docs/kv_dance_import.md for origin and changes.
"""Exact token-prefix plans for the isolated same-model baseline.

Reuse is scoped to the request namespace. The runtime additionally binds
model, adapter, numeric format and layer to its stored pages.
"""

from __future__ import annotations

from collections.abc import Sequence

from .contracts import RequestPlan, digest


def prefix_length(plan: RequestPlan) -> int:
    if (
        len(plan.chunks) != 2
        or plan.chunks[0].role != "reuse"
        or plan.chunks[0].start != 0
        or plan.chunks[1].role != "recompute"
        or plan.chunks[1].start != plan.chunks[0].end
        or plan.chunks[1].end != len(plan.token_ids)
    ):
        raise ValueError("strict prefix needs one leading reuse chunk and a suffix")
    return plan.chunks[0].end


def layout_key(plan: RequestPlan) -> str:
    """A model-independent grouping key for matching seeds to queries."""
    return digest(
        [
            "strict-prefix-layout-v2",
            plan.namespace,
            plan.token_ids[: prefix_length(plan)],
        ]
    )


def paired_plans(
    source_ids: Sequence[int],
    target_ids: Sequence[int],
    *,
    source_namespace: str,
    source_task_id: str,
    target_namespace: str,
    target_task_id: str,
) -> tuple[RequestPlan, RequestPlan]:
    """Compute the actual LCP and leave at least one target token to sample."""
    source, target = tuple(source_ids), tuple(target_ids)
    if (
        not source
        or not target
        or any(type(token) is not int or token < 0 for token in (*source, *target))
    ):
        raise ValueError("source and target require nonempty nonnegative token IDs")
    limit = min(len(source) - 1, len(target) - 1)
    length = 0
    while length < limit and source[length] == target[length]:
        length += 1
    if length == 0:
        raise ValueError("source and target share no reusable token prefix")

    def make(ids: tuple[int, ...], operation: str, namespace: str, task_id: str):
        return RequestPlan.parse(
            {
                "version": 1,
                "operation": operation,
                "namespace": namespace,
                "task_id": task_id,
                "chunks": [
                    {"id": "exact_prefix", "role": "reuse", "start": 0, "end": length},
                    {
                        "id": "suffix",
                        "role": "recompute",
                        "start": length,
                        "end": len(ids),
                    },
                ],
            },
            ids,
        )

    return (
        make(source, "populate", source_namespace, source_task_id),
        make(target, "reuse", target_namespace, target_task_id),
    )
