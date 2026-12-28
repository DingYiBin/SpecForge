# coding=utf-8
"""vLLM-xyserve OpenAI-completions + Mooncake-status capture transport."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict, List

import torch

from specforge.algorithms.builtin import builtin_algorithm_registry
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
    SGLangServerCaptureAdapter,
)
from specforge.inference.adapters.windowed_capture import (
    WindowedServerCaptureAdapter,
)
from specforge.inference.adapters.xyserve_capture import (
    STATUS_BYTES,
    STATUS_KEY_PREFIX,
    XyServeServerCaptureAdapter,
)
from specforge.inference.capture import CaptureConfig
from specforge.runtime.contracts import PromptTask, SampleRef, SampleRefGroup
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from specforge.runtime.data_plane.windowed_spill_store import WindowedFileSpillStore
from specforge.training.disaggregated import _build_capture_adapters
from tests.test_runtime.test_server_capture import _FakeMooncakeStore

HIDDEN = 4
AUX_LAYERS = (1, 2, 3)
REQUIRED = {
    "input_ids",
    "loss_mask",
    "hidden_states",
    "target_last_hidden_states",
}


def _task(i: int, length: int = 10) -> PromptTask:
    return PromptTask(
        task_id=f"t{i}",
        run_id="run0",
        source_id="tokens",
        payload={
            "input_ids": list(range(1, length + 1)),
            "loss_mask": [0] * (length // 2) + [1] * (length - length // 2),
        },
        max_length=length,
    )


def _capture() -> CaptureConfig:
    return CaptureConfig.from_strategy(
        required_features=REQUIRED,
        aux_hidden_state_layer_ids=AUX_LAYERS,
        target_repr="hidden_state",
        target_hidden_size=HIDDEN,
    )


def _schema() -> ServerCaptureSchema:
    layout = (
        builtin_algorithm_registry()
        .resolve("dspark")
        .providers.server_streaming_for("text")
        .layout
    )
    return ServerCaptureSchema(
        aux_feature=layout.aux_feature,
        last_hidden_feature=layout.last_hidden_feature,
        passthrough=layout.passthrough,
        attention_mask_feature=layout.attention_mask_feature,
    )


def _dtype_str(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).replace("torch.", "")


class _XyServeStub:
    """Emulates the xyserve worker sink + HTTP completions endpoint."""

    def __init__(
        self,
        backend: _FakeMooncakeStore,
        *,
        status: str = "ok",
        write_status: bool = True,
    ) -> None:
        self.backend = backend
        self.status = status
        self.write_status = write_status
        self.requests: List[Dict[str, Any]] = []

    def _put(self, key: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().cpu().contiguous()
        self.backend.put_from(
            key, tensor.data_ptr(), tensor.numel() * tensor.element_size()
        )

    def __call__(self, url: str, json_body: Dict[str, Any], timeout: float):
        self.requests.append(json_body)
        assert url.endswith("/v1/completions")
        spec = json.loads(json_body["vllm_xargs"]["spec_capture"])
        sid = spec["sample_id"]
        gen = int(spec["gen"])
        store_id = spec["store_id"]
        length = len(json_body["prompt"])
        features: Dict[str, Dict[str, Any]] = {}

        if self.status == "ok":
            for artifact, name in spec["features"].items():
                if artifact == "aux":
                    tensor = torch.randn(
                        1, length, len(AUX_LAYERS) * HIDDEN, dtype=torch.bfloat16
                    )
                elif artifact == "last_hidden":
                    tensor = torch.randn(
                        1, length, HIDDEN, dtype=torch.bfloat16
                    )
                else:
                    raise AssertionError(f"unexpected artifact {artifact}")
                self._put(f"{store_id}/{sid}/g{gen}/{name}", tensor)
                features[name] = {
                    "shape": list(tensor.shape),
                    "dtype": _dtype_str(tensor),
                }

        if self.write_status:
            if self.status == "ok":
                status_payload = {
                    "sample_id": sid,
                    "store_id": store_id,
                    "gen": gen,
                    "status": "ok",
                    "aux_layer_ids": list(AUX_LAYERS),
                    "features": features,
                }
            else:
                status_payload = {
                    "sample_id": sid,
                    "store_id": store_id,
                    "gen": gen,
                    "status": "error",
                    "error": "injected capture error",
                }
            raw = json.dumps(status_payload).encode("utf-8")
            assert len(raw) <= STATUS_BYTES
            buffer = torch.zeros(STATUS_BYTES, dtype=torch.uint8)
            buffer[: len(raw)] = torch.tensor(list(raw), dtype=torch.uint8)
            self._put(
                f"{STATUS_KEY_PREFIX}/{store_id}/{sid}/g{gen}",
                buffer,
            )
        return {}


def _adapter(backend, stub, store, **kwargs):
    kwargs.setdefault("status_timeout_s", 1.0)
    kwargs.setdefault("poll_interval_s", 0.01)
    return XyServeServerCaptureAdapter(
        "http://server:8000",
        store,
        run_id="run0",
        algorithm="dspark",
        schema=_schema(),
        model_name="dsv4.1-flash",
        post_fn=stub,
        **kwargs,
    )


class XyServeCaptureTest(unittest.TestCase):
    def test_completes_ref_with_local_masks_and_server_targets(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        stub = _XyServeStub(backend)
        adapter = _adapter(backend, stub, store)
        task = _task(0)

        refs = adapter.produce_refs([task], capture=_capture())

        self.assertEqual(len(refs), 1)
        ref = refs[0]
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(ref.metadata["transport"], "vllm_xyserve_server_capture")
        self.assertEqual(ref.metadata["generation"], 1)
        self.assertEqual(
            set(ref.feature_specs),
            {"input_ids", "loss_mask", "hidden_states", "target_last_hidden_states"},
        )
        request = stub.requests[0]
        self.assertEqual(request["model"], "dsv4.1-flash")
        self.assertEqual(request["max_tokens"], 1)
        self.assertEqual(request["temperature"], 0.0)
        spec = json.loads(request["vllm_xargs"]["spec_capture"])
        self.assertEqual(set(spec["features"]), {"aux", "last_hidden"})
        self.assertEqual(spec["store_id"], "run0")
        self.assertEqual(spec["sample_id"], "run0:t0")

        tensors, handle = store.get(ref)
        self.assertEqual(tensors["input_ids"][0].tolist(), list(range(1, 11)))
        self.assertEqual(
            tensors["loss_mask"][0].tolist(), [0] * 5 + [1] * 5
        )
        self.assertEqual(tensors["hidden_states"].shape, (1, 10, 12))
        self.assertEqual(
            tensors["target_last_hidden_states"].shape, (1, 10, HIDDEN)
        )
        self.assertEqual(
            ref.feature_specs["target_last_hidden_states"].target_repr,
            "hidden_state",
        )
        status_key = (
            f"{STATUS_KEY_PREFIX}/run0/run0:t0/g1"
        )
        self.assertNotIn(status_key, backend._d)
        store.release(handle)

    def test_status_removal_bypasses_read_lease_with_force(self):
        import time as _time

        class _LeaseFake(_FakeMooncakeStore):
            """A read grants a lease; only a forced remove succeeds."""

            def __init__(self):
                super().__init__()
                self._lease_until = {}
                self.force_removes = 0

            def _grant(self, key):
                self._lease_until[key] = _time.monotonic() + 60.0

            def is_exist(self, key):
                self._grant(key)
                return super().is_exist(key)

            def get_into(self, key, ptr, size):
                self._grant(key)
                return super().get_into(key, ptr, size)

            def remove(self, key, force=False):
                if not force and _time.monotonic() < self._lease_until.get(
                    key, 0.0
                ):
                    return -706
                if force:
                    self.force_removes += 1
                    self._lease_until.pop(key, None)
                return super().remove(key, force=force)

        backend = _LeaseFake()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        adapter = _adapter(backend, _XyServeStub(backend), store)

        refs = adapter.produce_refs([_task(0)], capture=_capture())

        self.assertIsInstance(refs[0], SampleRef)
        status_key = f"{STATUS_KEY_PREFIX}/run0/run0:t0/g1"
        self.assertNotIn(status_key, backend._d)
        self.assertGreaterEqual(backend.force_removes, 1)

    def test_status_error_is_a_retryable_capture_failure(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        stub = _XyServeStub(backend, status="error")
        adapter = _adapter(backend, stub, store)

        results = adapter.produce_refs([_task(0)], capture=_capture())

        self.assertEqual(len(results), 1)
        failure = results[0]
        self.assertIsInstance(failure, ServerCaptureFailure)
        self.assertIn("injected capture error", failure.reason)
        self.assertTrue(failure.retryable)
        self.assertNotIn(
            f"{STATUS_KEY_PREFIX}/run0/run0:t0/g1", backend._d
        )

    def test_missing_status_times_out(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        stub = _XyServeStub(backend, write_status=False)
        adapter = _adapter(
            backend,
            stub,
            store,
            status_timeout_s=0.02,
            poll_interval_s=0.01,
        )

        results = adapter.produce_refs([_task(0)], capture=_capture())

        self.assertIsInstance(results[0], ServerCaptureFailure)
        self.assertTrue(results[0].retryable)
        self.assertIn("timed out waiting", results[0].reason)
        store.discard_external_attempts()

    def test_adapter_selection_uses_vllm_transport(self):
        algorithm = builtin_algorithm_registry().resolve("dspark")
        store = MooncakeFeatureStore(store=_FakeMooncakeStore(), store_id="run0")
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                target_backend="vllm",
                served_model_name="dsv4.1-flash",
                target_model_path="target",
            ),
            run_id="run0",
            deployment=SimpleNamespace(
                disaggregated=SimpleNamespace(
                    server_urls=["http://server:8000"]
                )
            ),
        )

        adapters = _build_capture_adapters(
            cfg,
            algorithm=algorithm,
            store=store,
            capture_schema=_schema(),
            input_adapter=None,
        )

        self.assertEqual(len(adapters), 1)
        self.assertIsInstance(adapters[0], XyServeServerCaptureAdapter)
        cfg.model.target_backend = "sglang"
        adapters = _build_capture_adapters(
            cfg,
            algorithm=algorithm,
            store=store,
            capture_schema=_schema(),
            input_adapter=None,
        )
        self.assertIsInstance(adapters[0], SGLangServerCaptureAdapter)

    def test_retry_reuses_fixed_capture_generation_with_replace(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        stub = _XyServeStub(backend)
        adapter = _adapter(backend, stub, store)
        task = replace(_task(0), attempt=1)

        refs = adapter.produce_refs([task], capture=_capture())

        self.assertIsInstance(refs[0], SampleRef)
        spec = json.loads(stub.requests[0]["vllm_xargs"]["spec_capture"])
        self.assertEqual(spec["gen"], 1)
        self.assertTrue(spec["replace"])
        self.assertEqual(refs[0].metadata["generation"], 1)

    def test_windowed_parent_fanout_with_xyserve_parent(self):
        backend = _FakeMooncakeStore()
        mooncake = MooncakeFeatureStore(store=backend, store_id="run0")
        with tempfile.TemporaryDirectory() as directory:
            store = WindowedFileSpillStore(
                mooncake,
                spill_root=directory,
                run_id="run0",
            )
            stub = _XyServeStub(backend)
            parent_source = _adapter(backend, stub, store)
            adapter = WindowedServerCaptureAdapter(
                parent_source,
                store,
                child_length=4,
                overlap=1,
                children_per_parent=3,
            )
            task = _task(0, length=10)

            results = adapter.produce_refs([task], capture=_capture())

            self.assertEqual(len(results), 1)
            group = results[0]
            self.assertIsInstance(group, SampleRefGroup)
            self.assertEqual(len(group.refs), 3)
            for window_index, ref in enumerate(group.refs):
                self.assertTrue(ref.feature_store_uri.startswith("file://"))
                self.assertEqual(
                    ref.metadata["window_index"], window_index
                )
                tensors, handle = store.get(ref)
                start = window_index * 3
                self.assertEqual(
                    tensors["input_ids"][0].tolist(),
                    list(range(1 + start, 1 + start + 4)),
                )
                self.assertEqual(tensors["hidden_states"].shape, (1, 4, 12))
                self.assertEqual(
                    tensors["target_last_hidden_states"].shape,
                    (1, 4, HIDDEN),
                )
                store.release(handle)
                store.abort(ref.sample_id, reason="consumed")
            # The parent and its capture status are released from Mooncake.
            self.assertNotIn("run0/run0:t0/g1/hidden_states", backend._d)
            self.assertNotIn(
                f"{STATUS_KEY_PREFIX}/run0/run0:t0/g1", backend._d
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
