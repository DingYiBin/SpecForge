# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""vLLM-xyserve spec-capture transport for online DSpark training.

vLLM-xyserve (the Ascend-oriented vLLM adaptation) accepts the capture request
through ``SamplingParams.extra_args["spec_capture"]`` and writes both the
target tensors and a fixed-size commit-status object directly into Mooncake.
Unlike the SGLang transport, the HTTP response carries no capture metadata; the
client polls the status object and then composes one :class:`SampleRef` from the
server-written target features plus the locally supplied token/mask features.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import torch

from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
)
from specforge.inference.capture import (
    CaptureConfig,
    CaptureMismatchError,
    verify_capture_specs,
)
from specforge.runtime.contracts import (
    SCHEMA_VERSION,
    FeatureSpec,
    PromptTask,
    SampleRef,
)
from specforge.runtime.data_plane.feature_store import spec_from_tensor

logger = logging.getLogger(__name__)

STATUS_KEY_PREFIX = "__xyserve_spec_capture_status__"
STATUS_BYTES = 4096

_DTYPE_BYTES = {
    "float64": 8,
    "int64": 8,
    "float32": 4,
    "int32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


def _spec_nbytes(shape: Tuple[int, ...], dtype: str) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n * _DTYPE_BYTES.get(dtype, 2)


def _default_post(url: str, json_body: Dict[str, Any], timeout: float):
    import requests

    response = requests.post(url, json=json_body, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/completions"
    return base + "/v1/completions"


class XyServeServerCaptureAdapter:
    """RefSource over a vLLM-xyserve capture server.

    One request is sent per :class:`PromptTask` through the OpenAI completions
    endpoint. The request's ``vllm_xargs.spec_capture`` asks the server to write
    ``aux`` and ``last_hidden`` into the run's Mooncake namespace. After the
    HTTP response, the adapter waits for the capture status object, builds the
    target feature specs from that status, writes ``input_ids``/``loss_mask``/
    attention-mask locally under the same sample generation, verifies the
    resulting contract, and adopts the composed ref.
    """

    def __init__(
        self,
        base_url: str,
        store,
        *,
        run_id: str,
        algorithm: str,
        schema: ServerCaptureSchema,
        model_name: str,
        request_input_adapter=None,
        timeout_s: float = 900.0,
        status_timeout_s: float = 900.0,
        poll_interval_s: float = 0.2,
        post_fn: Optional[Callable[..., Any]] = None,
        target_model_version: str = "unknown",
    ) -> None:
        del request_input_adapter  # the vLLM transport consumes token ids
        required_store_api = (
            "adopt",
            "discard_external_attempts",
            "store_id",
            "track_external_attempt",
            "read_raw_bytes",
            "remove_raw_key",
            "write_external_features",
        )
        missing_store_api = [
            name for name in required_store_api if not hasattr(store, name)
        ]
        if missing_store_api:
            raise TypeError(
                "XyServeServerCaptureAdapter needs a MooncakeFeatureStore-like "
                f"store; missing {missing_store_api}"
            )
        if not isinstance(schema, ServerCaptureSchema):
            raise TypeError("schema must be an injected ServerCaptureSchema")
        if not algorithm:
            raise ValueError("algorithm must be non-empty")
        if not model_name:
            raise ValueError("model_name must be non-empty")
        if timeout_s <= 0 or status_timeout_s <= 0:
            raise ValueError("capture timeouts must be positive")
        if poll_interval_s <= 0:
            raise ValueError("status polling interval must be positive")
        self.base_url = base_url.rstrip("/")
        self.store = store
        self.run_id = run_id
        self.schema = schema
        self.strategy = algorithm
        self.model_name = model_name
        self.timeout_s = float(timeout_s)
        self.status_timeout_s = float(status_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.post_fn = post_fn or _default_post
        self.target_model_version = target_model_version
        self._healthy = True

    def _sample_id(self, task: PromptTask) -> str:
        return f"{self.run_id}:{task.task_id}"

    @staticmethod
    def _status_key(*, store_id: str, sample_id: str, generation: int) -> str:
        return (
            f"{STATUS_KEY_PREFIX}/{store_id}/{sample_id}/g{int(generation)}"
        )

    def _server_features(self) -> Dict[str, str]:
        features: Dict[str, str] = {}
        if self.schema.aux_feature is not None:
            features["aux"] = self.schema.aux_feature
        if self.schema.last_hidden_feature is not None:
            features["last_hidden"] = self.schema.last_hidden_feature
        if not features:
            raise ValueError(
                "vLLM-xyserve capture requires at least one of aux/last_hidden"
            )
        return features

    def _local_tensors(self, task: PromptTask) -> Dict[str, torch.Tensor]:
        input_ids = list(task.payload["input_ids"])
        length = len(input_ids)
        tensors: Dict[str, torch.Tensor] = {}
        for feature_name, payload_key, trailing in self.schema.passthrough:
            if payload_key == "input_ids":
                data = input_ids
            else:
                if payload_key not in task.payload:
                    raise ValueError(
                        f"task {task.task_id}: required capture payload "
                        f"{payload_key!r} is missing"
                    )
                data = list(task.payload[payload_key])
            if len(data) != length:
                raise ValueError(
                    f"task {task.task_id}: payload {payload_key!r} length "
                    f"{len(data)} != input_ids length {length}"
                )
            tensor = torch.tensor(data, dtype=torch.int64)
            shape = (1, length, *trailing)
            tensors[feature_name] = tensor.reshape(shape)
        if self.schema.attention_mask_feature is not None:
            tensors[self.schema.attention_mask_feature] = torch.ones(
                (1, length), dtype=torch.int64
            )
        return tensors

    def _spec_capture_payload(
        self, task: PromptTask, *, generation: int
    ) -> Dict[str, Any]:
        features = self._server_features()
        return {
            "store_id": str(self.store.store_id),
            "sample_id": self._sample_id(task),
            "gen": int(generation),
            "replace": int(task.attempt) > 0,
            "features": features,
        }

    def _read_status(
        self, *, store_id: str, sample_id: str, generation: int
    ) -> Optional[Dict[str, Any]]:
        status_key = self._status_key(
            store_id=store_id, sample_id=sample_id, generation=generation
        )
        deadline = time.monotonic() + self.status_timeout_s
        while True:
            raw = self.store.read_raw_bytes(status_key, size=STATUS_BYTES)
            if raw is not None:
                try:
                    payload = json.loads(raw.rstrip(b" \x00").decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = None
                if isinstance(payload, dict):
                    self._remove_status(status_key)
                    return payload
            if time.monotonic() >= deadline:
                return None
            time.sleep(self.poll_interval_s)

    def _remove_status(self, status_key: str) -> None:
        try:
            # Reading the status granted a Mooncake read lease. Force the
            # delete: the payload is already consumed and this key has no
            # other reader, so waiting out the 10s lease would leak one 4KB
            # marker per parent forever.
            removed = self.store.remove_raw_key(status_key, force=True)
        except Exception as exc:  # best-effort: status is small but hard-pinned
            logger.warning(
                "vLLM-xyserve capture status removal failed for %s: %s",
                status_key,
                exc,
            )
            return
        if not removed:
            logger.warning(
                "vLLM-xyserve capture status was not removed for %s", status_key
            )

    def _ref_from_status(
        self,
        task: PromptTask,
        status: Dict[str, Any],
        *,
        generation: int,
        capture: CaptureConfig,
        local_specs: Dict[str, FeatureSpec],
        server_feature_names: List[str],
    ) -> SampleRef:
        sample_id = self._sample_id(task)
        feats = status.get("features")
        if not isinstance(feats, Mapping):
            raise RuntimeError(
                f"vLLM-xyserve capture status for {sample_id} has no features"
            )
        specs: Dict[str, FeatureSpec] = {}
        nbytes = 0
        for name in server_feature_names:
            meta = feats.get(name)
            if not isinstance(meta, Mapping):
                raise RuntimeError(
                    f"vLLM-xyserve capture status for {sample_id} is missing "
                    f"feature {name!r}; got {sorted(feats)}"
                )
            shape = tuple(int(dim) for dim in meta.get("shape", ()))
            dtype = str(meta.get("dtype"))
            extra: Dict[str, Any] = {}
            if name == self.schema.last_hidden_feature:
                extra["target_repr"] = capture.target_repr
                if capture.vocab_map_version:
                    extra["target_meta"] = {
                        "vocab_map_version": capture.vocab_map_version
                    }
            specs[name] = FeatureSpec(name=name, shape=shape, dtype=dtype, **extra)
            nbytes += _spec_nbytes(shape, dtype)
        overlap = sorted(set(specs) & set(local_specs))
        if overlap:
            raise RuntimeError(
                f"vLLM-xyserve capture for {sample_id} server/local feature "
                f"names overlap: {overlap}"
            )
        specs.update(local_specs)
        nbytes += sum(
            _spec_nbytes(spec.shape, spec.dtype) for spec in local_specs.values()
        )
        num_tokens = int(task.metadata.get("num_tokens", 0)) or len(
            task.payload["input_ids"]
        )
        return SampleRef(
            sample_id=sample_id,
            run_id=self.run_id,
            source_task_id=task.task_id,
            feature_store_uri=f"mooncake://{self.store.store_id}/{sample_id}",
            feature_keys={name: f"{sample_id}/{name}" for name in specs},
            feature_specs=specs,
            strategy=self.strategy,
            schema_version=SCHEMA_VERSION,
            target_model_version=self.target_model_version,
            tokenizer_version=str(task.metadata.get("tokenizer_version", "unknown")),
            num_tokens=num_tokens,
            estimated_bytes=nbytes,
            metadata={
                "run_id": self.run_id,
                "source_task_id": task.task_id,
                "strategy": self.strategy,
                "target_repr": capture.target_repr,
                "vocab_map_version": capture.vocab_map_version,
                "transport": "vllm_xyserve_server_capture",
                "server": self.base_url,
                "generation": int(generation),
            },
        )

    def _produce_one(
        self, task: PromptTask, *, capture: CaptureConfig
    ) -> Union[SampleRef, ServerCaptureFailure]:
        sample_id = self._sample_id(task)
        # vLLM-xyserve keys a retry by the same sample generation and relies
        # on replace=true to overwrite its previous objects.
        generation = 1
        server_features = self._server_features()
        local_tensors = self._local_tensors(task)
        local_specs = {
            name: spec_from_tensor(name, tensor)
            for name, tensor in local_tensors.items()
        }
        feature_names = list(server_features.values()) + list(local_specs)
        if len(set(feature_names)) != len(feature_names):
            raise ValueError(
                f"task {task.task_id}: duplicate capture feature names "
                f"{feature_names}"
            )
        self.store.track_external_attempt(
            sample_id, generation=generation, feature_names=feature_names
        )
        spec = self._spec_capture_payload(task, generation=generation)
        body = {
            "model": self.model_name,
            "prompt": list(task.payload["input_ids"]),
            "max_tokens": 1,
            "temperature": 0.0,
            "vllm_xargs": {
                "spec_capture": json.dumps(
                    spec, ensure_ascii=False, separators=(",", ":")
                )
            },
        }
        self.post_fn(
            _completions_url(self.base_url),
            json_body=body,
            timeout=self.timeout_s,
        )
        status = self._read_status(
            store_id=str(self.store.store_id),
            sample_id=sample_id,
            generation=generation,
        )
        if status is None:
            return ServerCaptureFailure(
                task_id=task.task_id,
                reason=(
                    "xyserve_capture: timed out waiting for the Mooncake "
                    "capture status object; check Mooncake endpoint/store_id "
                    "and the server's VLLM_XYSERVE_ENABLE_SPEC_CAPTURE setting"
                ),
                retryable=True,
            )
        identity = {
            "sample_id": status.get("sample_id"),
            "store_id": status.get("store_id"),
            "gen": status.get("gen"),
        }
        expected_identity = {
            "sample_id": sample_id,
            "store_id": str(self.store.store_id),
            "gen": generation,
        }
        if identity != expected_identity:
            raise RuntimeError(
                "vLLM-xyserve capture status has the wrong identity for task "
                f"{task.task_id}: {identity} != {expected_identity}"
            )
        if status.get("status") != "ok":
            error = status.get("error", "capture status is not ok")
            logger.warning(
                "vLLM-xyserve capture failed for sample=%s generation=%s: %s",
                sample_id,
                generation,
                error,
            )
            return ServerCaptureFailure(
                task_id=task.task_id,
                reason=f"xyserve_capture:{error}",
                retryable=True,
            )
        self.store.write_external_features(
            sample_id, generation=generation, tensors=local_tensors
        )
        ref = self._ref_from_status(
            task,
            status,
            generation=generation,
            capture=capture,
            local_specs=local_specs,
            server_feature_names=list(server_features.values()),
        )
        expected_len = len(task.payload["input_ids"])
        short = {
            name: spec.shape
            for name, spec in ref.feature_specs.items()
            if len(spec.shape) >= 2 and spec.shape[1] != expected_len
        }
        if short:
            self.store.adopt(ref)
            self.store.abort(ref.sample_id, reason="seq-len-mismatch")
            return ServerCaptureFailure(
                task_id=task.task_id,
                reason=(
                    "xyserve_capture: captured seq len != prompt len "
                    f"{expected_len} for {short}; disable chunked prefill, "
                    "prefix caching and bounded replay on the capture server"
                ),
                retryable=False,
            )
        try:
            recorded_aux_layer_ids = status.get("aux_layer_ids")
            if capture.aux_hidden_state_layer_ids and recorded_aux_layer_ids is None:
                raise CaptureMismatchError(
                    f"[{ref.sample_id}] capture omitted aux-layer ids; cannot "
                    "verify requested layers "
                    f"{capture.aux_hidden_state_layer_ids}"
                )
            verify_capture_specs(
                ref.feature_specs,
                capture,
                sample_id=ref.sample_id,
                recorded_aux_layer_ids=(
                    tuple(recorded_aux_layer_ids)
                    if recorded_aux_layer_ids is not None
                    else None
                ),
                aux_feature_name=self.schema.aux_feature or "hidden_state",
                target_feature_name=self.schema.last_hidden_feature or "target",
            )
        except CaptureMismatchError as exc:
            self.store.adopt(ref)
            self.store.abort(ref.sample_id, reason=f"contract:{exc}")
            return ServerCaptureFailure(
                task_id=task.task_id, reason=str(exc), retryable=False
            )
        self.store.adopt(ref)
        return ref

    def produce_refs(
        self, tasks: List[PromptTask], *, capture: CaptureConfig
    ) -> List[Union[SampleRef, ServerCaptureFailure]]:
        return [self._produce_one(task, capture=capture) for task in tasks]

    def health(self) -> Dict[str, Any]:
        return {
            "healthy": self._healthy,
            "backend": "vllm_xyserve_server_capture",
            "base_url": self.base_url,
            "model_name": self.model_name,
            "strategy": self.strategy,
        }


__all__ = [
    "STATUS_BYTES",
    "STATUS_KEY_PREFIX",
    "XyServeServerCaptureAdapter",
]
