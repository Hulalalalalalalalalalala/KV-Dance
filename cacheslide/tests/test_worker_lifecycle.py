# Modified for KV-Dance. See docs/kv_dance_import.md for origin and changes.
"""CPU-only worker lifecycle contract; this does not instantiate native CUDA."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

import cacheslide_vllm


@pytest.fixture
def worker_class(monkeypatch):
    native = types.ModuleType("vllm.v1.worker.gpu_worker")

    class NativeWorker:
        def init_device(self):
            self.native_init_called = True

        def compile_or_warm_up_model(self):
            self.native_warmup_called = True
            if getattr(self, "fail_native_warmup", False):
                raise RuntimeError("simulated native warmup failure")
            self.model_runner.add_requests(self.synthetic_warmup_batch)
            return "native warmup finished"

        def shutdown(self):
            self.native_shutdown_called = True

    native.Worker = NativeWorker
    monkeypatch.setitem(sys.modules, native.__name__, native)
    path = Path(cacheslide_vllm.__file__).with_name("worker.py")
    spec = importlib.util.spec_from_file_location("cacheslide_vllm._worker_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CacheSlideWorker


def test_worker_metrics_and_shutdown_drain_owned_runtime(worker_class):
    events = []
    runtime = types.SimpleNamespace(
        last_metrics={"cache_hit": True}, close=lambda: events.append("closed")
    )
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(cacheslide_runtime=runtime)
    )
    worker = object.__new__(worker_class)
    worker.model_runner = types.SimpleNamespace(model=model, get_model=lambda: model)
    receipt = worker.cacheslide_metrics()
    receipt["cache_hit"] = False
    assert runtime.last_metrics["cache_hit"]
    worker.shutdown()
    assert events == ["closed"] and worker.native_shutdown_called


def test_native_shutdown_still_runs_if_store_cleanup_fails(worker_class):
    def fail():
        raise OSError("simulated cache I/O failure")

    model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            cacheslide_runtime=types.SimpleNamespace(close=fail)
        )
    )
    worker = object.__new__(worker_class)
    worker.model_runner = types.SimpleNamespace(model=model, get_model=lambda: model)
    with pytest.raises(OSError, match="simulated"):
        worker.shutdown()
    assert worker.native_shutdown_called


def test_partial_worker_initialization_can_shutdown(worker_class):
    worker = object.__new__(worker_class)
    worker.shutdown()
    assert worker.native_shutdown_called


class _V2Runner:
    def __init__(self):
        self.model = None
        self.added = []

    def execute_model(self, *args, **kwargs):
        return None

    def prepare_inputs(self, *args, **kwargs):
        return None

    def add_requests(self, batch):
        self.added.extend(batch.scheduled_new_reqs)

    def _remove_request(self, request_id):
        return True


def _new_request(*, req_id, prompt_logprobs):
    tokens = [0, 1]
    return types.SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=tokens,
        prefill_token_ids=tokens,
        sampling_params=types.SimpleNamespace(
            prompt_logprobs=prompt_logprobs,
            extra_args={"cacheslide": {"version": 1}},
        ),
        num_computed_tokens=0,
        mm_features=[],
        prompt_embeds=None,
        lora_request=None,
    )


def test_v2_native_synthetic_warmup_precedes_real_request_adapter(worker_class):
    worker = object.__new__(worker_class)
    worker.model_runner = _V2Runner()
    worker.use_v2_model_runner = True
    synthetic = _new_request(req_id="_warmup_0_", prompt_logprobs=1)
    worker.synthetic_warmup_batch = types.SimpleNamespace(
        scheduled_new_reqs=[synthetic]
    )

    worker.init_device()
    assert worker.native_init_called
    assert not hasattr(worker.model_runner, "_cacheslide_adapter_installed")
    assert worker.compile_or_warm_up_model() == "native warmup finished"
    assert worker.native_warmup_called
    assert worker.model_runner.added == [synthetic]
    assert worker.model_runner._cacheslide_adapter_installed
    assert worker.model_runner._cacheslide_runner_version == "v2"

    # Once the engine is ready, the same unsupported input is still rejected.
    with pytest.raises(ValueError, match="without prompt logprobs"):
        worker.model_runner.add_requests(worker.synthetic_warmup_batch)
    real = _new_request(req_id="real", prompt_logprobs=None)
    worker.model_runner.add_requests(
        types.SimpleNamespace(scheduled_new_reqs=[real])
    )
    assert worker.model_runner.added == [synthetic, real]


def test_failed_native_warmup_never_enables_request_adapter(worker_class):
    worker = object.__new__(worker_class)
    worker.model_runner = _V2Runner()
    worker.use_v2_model_runner = True
    worker.fail_native_warmup = True
    worker.synthetic_warmup_batch = types.SimpleNamespace(scheduled_new_reqs=[])
    with pytest.raises(RuntimeError, match="simulated native warmup failure"):
        worker.compile_or_warm_up_model()
    assert not hasattr(worker.model_runner, "_cacheslide_adapter_installed")
