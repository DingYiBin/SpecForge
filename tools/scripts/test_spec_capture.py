#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-xyserve project
"""spec-capture token id 往返验证脚本。

脚本向 xyserve 的 OpenAI completions 接口发送一条带 ``spec_capture`` 的
请求，等待服务端把状态对象写入 Mooncake，然后读取 token ids feature，
与服务端实际接收的输入做逐元素比对。适合验证：

- HTTP 请求中的 ``vllm_xargs.spec_capture`` 是否被正确透传；
- 服务端 prefill 行切片是否与发送的 token 序列一致；
- Mooncake feature key、状态对象和固定长度状态缓冲区是否可读。

服务端必须已按 vllm-xyserve 的 ``docs/spec_capture/README.md`` 启动，并保持
``VLLM_XYSERVE_ENABLE_SPEC_CAPTURE=1``。Mooncake 连接参数沿用服务端同一套
环境变量；训练侧启动 master 时，采集服务与训练侧需要指向同一个 master。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import torch

STATUS_KEY_PREFIX = "__xyserve_spec_capture_status__"
STATUS_BYTES = 4096
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(b|kb|mb|gb)?\s*$", re.IGNORECASE)
_TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def _size_bytes(value: Any, *, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid size value: {value!r}")
    if isinstance(value, int):
        return value
    match = _SIZE_RE.match(str(value))
    if match is None:
        raise ValueError(f"invalid size value: {value!r}")
    unit = (match.group(2) or "b").lower()
    multiplier = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3}[unit]
    return int(float(match.group(1)) * multiplier)


def _load_mooncake_config() -> dict[str, Any]:
    raw = os.environ.get("MOONCAKE_CONFIG")
    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("MOONCAKE_CONFIG is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("MOONCAKE_CONFIG must be a JSON object")
        return data
    path = os.environ.get("MOONCAKE_CONFIG_PATH")
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read MOONCAKE_CONFIG_PATH {path!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("MOONCAKE_CONFIG_PATH must contain a JSON object")
    return data


def _feature_key(store_id: str, sample_id: str, gen: int, name: str) -> str:
    return f"{store_id}/{sample_id}/g{gen}/{name}"


def _status_key(store_id: str, sample_id: str, gen: int) -> str:
    return f"{STATUS_KEY_PREFIX}/{store_id}/{sample_id}/g{gen}"


def _local_hostname() -> str:
    value = os.environ.get("MOONCAKE_LOCAL_HOSTNAME")
    if value:
        return value
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "localhost"


class MooncakeClient:
    """读取 status / feature tensor 的 Mooncake 客户端。"""

    def __init__(self, args: argparse.Namespace) -> None:
        config = _load_mooncake_config()
        protocol = (
            args.protocol
            or os.environ.get("MOONCAKE_PROTOCOL")
            or config.get("protocol")
            or "tcp"
        )
        protocol = str(protocol).strip() or "tcp"
        master = (
            args.master
            or os.environ.get("MOONCAKE_MASTER_SERVER_ADDR")
            or os.environ.get("MOONCAKE_MASTER")
            or config.get("master_server_address")
            or "localhost:50051"
        )
        metadata = (
            args.metadata
            or os.environ.get("MOONCAKE_METADATA_SERVER")
            or config.get("metadata_server")
            or "http://localhost:8080/metadata"
        )

        if protocol == "tcp":
            os.environ.setdefault("MC_FORCE_TCP", "1")
        elif protocol == "ascend":
            import torch_npu  # noqa: F401

            torch.npu.set_device(int(os.environ.get("MOONCAKE_ASCEND_DEVICE", "0")))

        from mooncake.store import MooncakeDistributedStore

        setup_kwargs: dict[str, Any] = {}
        tenant_id = os.environ.get("MOONCAKE_TENANT_ID", config.get("tenant_id"))
        if tenant_id and tenant_id != "default":
            setup_kwargs["tenant_id"] = tenant_id
        self.store = MooncakeDistributedStore()
        rc = self.store.setup(
            local_hostname=_local_hostname(),
            metadata_server=str(metadata),
            global_segment_size=_size_bytes(
                args.global_segment_size
                or os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE")
                or config.get("global_segment_size"),
                default=1 << 30,
            ),
            local_buffer_size=_size_bytes(
                args.local_buffer_size
                or os.environ.get("MOONCAKE_LOCAL_BUFFER_SIZE")
                or config.get("local_buffer_size"),
                default=1 << 30,
            ),
            protocol=protocol,
            rdma_devices=str(
                args.rdma_devices
                or os.environ.get("MOONCAKE_RDMA_DEVICES")
                or config.get("device_name")
                or ""
            ),
            master_server_addr=str(master),
            **setup_kwargs,
        )
        if rc is not None and int(rc) != 0:
            raise RuntimeError(f"mooncake setup failed (status {rc})")
        self.protocol = protocol
        self.master = master
        self.metadata = metadata

    def _get_into(self, key: str, tensor: torch.Tensor) -> None:
        nbytes = tensor.element_size() * tensor.numel()
        registered = False
        with contextlib.suppress(Exception):
            self.store.register_buffer(tensor.data_ptr(), nbytes)
            registered = True
        try:
            rc = self.store.get_into(key, tensor.data_ptr(), nbytes)
        finally:
            if registered:
                with contextlib.suppress(Exception):
                    self.store.unregister_buffer(tensor.data_ptr())
        if rc is None or int(rc) < 0:
            raise RuntimeError(f"mooncake get_into failed (status {rc}) for {key}")
        if int(rc) != nbytes:
            raise RuntimeError(
                f"mooncake get_into short read for {key}: got {rc} of {nbytes} bytes"
            )

    def exists(self, key: str) -> bool:
        rc = self.store.is_exist(key)
        return rc is not None and int(rc) == 1

    def get_status(self, key: str) -> dict[str, Any] | None:
        if not self.exists(key):
            return None
        buffer = torch.empty(STATUS_BYTES, dtype=torch.uint8)
        self._get_into(key, buffer)
        try:
            return json.loads(bytes(buffer.tolist()).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # status 可能还在写入，继续轮询。
            return None

    def get_tensor(self, key: str, shape: list[int], dtype: str) -> torch.Tensor:
        torch_dtype = _TORCH_DTYPES.get(str(dtype))
        if torch_dtype is None:
            raise ValueError(f"unsupported feature dtype {dtype!r}")
        tensor = torch.empty(tuple(int(dim) for dim in shape), dtype=torch_dtype)
        self._get_into(key, tensor)
        return tensor

    def remove_quiet(self, key: str, retries: int = 3, delay_s: float = 12.0) -> None:
        rc = None
        for attempt in range(1, retries + 1):
            try:
                rc = self.store.remove(key)
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: mooncake remove {key} raised: {exc}", file=sys.stderr)
                return
            if rc is None or int(rc) == 0:
                return
            if attempt < retries:
                time.sleep(delay_s)
        print(
            f"WARNING: mooncake remove {key} failed (status {rc}) "
            f"after {retries} attempts",
            file=sys.stderr,
        )


def _parse_token_ids(text: str) -> list[int]:
    text = text.strip()
    if not text:
        raise ValueError("token id list is empty")
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in data
        ):
            raise ValueError("token id JSON must be a list of integers")
        return data
    return [int(part) for part in re.split(r"[,\s]+", text) if part]


def _load_token_ids(args: argparse.Namespace) -> list[int]:
    if args.token_ids is not None:
        token_ids = _parse_token_ids(args.token_ids)
    elif args.token_ids_file is not None:
        token_ids = _parse_token_ids(
            Path(args.token_ids_file).read_text(encoding="utf-8")
        )
    else:
        rng = random.Random(args.seed)
        token_ids = [rng.randrange(args.vocab_size) for _ in range(args.num_tokens)]
    if not token_ids:
        raise ValueError("token id list is empty")
    if len(token_ids) > 16:
        preview = f"{token_ids[:4]} ... {token_ids[-4:]}"
    else:
        preview = str(token_ids)
    print(f"token ids: len={len(token_ids)} {preview}", flush=True)
    return token_ids


def _completions_url(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/v1/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/completions"
    return url + "/v1/completions"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Send a spec-capture request to vLLM and verify the token ids "
            "written to Mooncake"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="vLLM OpenAI completions endpoint or base URL",
    )
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument(
        "--token-ids",
        default=None,
        help="comma/space-separated token ids or a JSON integer list",
    )
    parser.add_argument(
        "--token-ids-file",
        default=None,
        help="file containing token ids (JSON list or comma/space separated)",
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=16,
        help="number of random tokens when no token list is supplied",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=129280,
        help="vocabulary size used for random token generation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--store-id", default="xyserve-spec-test")
    parser.add_argument("--run-id", default="spec-capture-test")
    parser.add_argument(
        "--sample-id",
        default=None,
        help="sample id; defaults to a unique id under --run-id",
    )
    parser.add_argument("--gen", type=int, default=1)
    parser.add_argument(
        "--replace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replace existing keys for the same sample/gen",
    )
    parser.add_argument("--input-ids-feature", default="input_ids")
    parser.add_argument("--aux-feature", default="hidden_states")
    parser.add_argument("--last-hidden-feature", default="target_last_hidden_states")
    parser.add_argument(
        "--token-ids-only",
        action="store_true",
        help="request only token_ids instead of aux/last_hidden/token_ids",
    )
    parser.add_argument(
        "--status-timeout",
        type=float,
        default=120.0,
        help="seconds to wait for the Mooncake status object",
    )
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--protocol", default=None, help="Mooncake protocol override")
    parser.add_argument("--master", default=None, help="Mooncake master override")
    parser.add_argument("--metadata", default=None, help="Mooncake metadata override")
    parser.add_argument("--global-segment-size", default=None)
    parser.add_argument("--local-buffer-size", default=None)
    parser.add_argument("--rdma-devices", default=None)
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="remove feature objects and status after the check",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.token_ids is not None and args.token_ids_file is not None:
        print("FAIL: use only one of --token-ids and --token-ids-file", flush=True)
        return 2

    token_ids = _load_token_ids(args)
    sample_id = args.sample_id or f"{args.run_id}:{uuid.uuid4().hex[:12]}"
    print(f"sample_id: {sample_id}", flush=True)

    reader = MooncakeClient(args)
    print(
        f"mooncake: protocol={reader.protocol} master={reader.master} "
        f"metadata={reader.metadata}",
        flush=True,
    )

    features = {"token_ids": args.input_ids_feature}
    if not args.token_ids_only:
        features["aux"] = args.aux_feature
        features["last_hidden"] = args.last_hidden_feature
    spec = {
        "store_id": args.store_id,
        "sample_id": sample_id,
        "gen": args.gen,
        "replace": args.replace,
        "features": features,
    }

    import requests

    payload = {
        "model": args.model,
        "prompt": token_ids,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "vllm_xargs": {
            "spec_capture": json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
        },
    }
    url = _completions_url(args.url)
    print(f"POST {url} ...", flush=True)
    try:
        response = requests.post(url, json=payload, timeout=args.timeout)
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: HTTP request failed: {exc}", flush=True)
        return 2
    if response.status_code != 200:
        print(
            f"FAIL: HTTP {response.status_code}: {response.text[:2000]}",
            flush=True,
        )
        return 2

    status_name = _status_key(args.store_id, sample_id, args.gen)
    deadline = time.monotonic() + args.status_timeout
    status = None
    while time.monotonic() < deadline:
        status = reader.get_status(status_name)
        if status is not None:
            break
        time.sleep(args.poll_interval)
    if status is None:
        print(
            f"FAIL: no spec-capture status at {status_name} after "
            f"{args.status_timeout:.1f}s",
            flush=True,
        )
        return 1
    if status.get("status") != "ok":
        print(
            f"FAIL: spec-capture status error: {status.get('error')}",
            flush=True,
        )
        if args.cleanup:
            for name in features.values():
                reader.remove_quiet(
                    _feature_key(args.store_id, sample_id, args.gen, name)
                )
            reader.remove_quiet(status_name)
        return 1

    status_features = status.get("features") or {}
    if args.input_ids_feature not in status_features:
        print(
            f"FAIL: status missing token feature {args.input_ids_feature!r}: "
            f"{list(status_features)}",
            flush=True,
        )
        return 1

    token_meta = status_features[args.input_ids_feature]
    token_key = _feature_key(
        args.store_id,
        sample_id,
        args.gen,
        args.input_ids_feature,
    )
    fetched = reader.get_tensor(token_key, token_meta["shape"], token_meta["dtype"])
    sent = torch.tensor(token_ids, dtype=torch.int64)
    fetched_flat = fetched.reshape(-1).to(torch.int64)

    ok = True
    if fetched_flat.numel() != sent.numel():
        print(
            f"FAIL: token count mismatch: sent={sent.numel()} "
            f"fetched={fetched_flat.numel()}",
            flush=True,
        )
        ok = False
    else:
        diff = (fetched_flat != sent).nonzero(as_tuple=True)[0]
        if diff.numel():
            first = int(diff[0])
            print(
                f"FAIL: {diff.numel()}/{sent.numel()} token ids differ; "
                f"first at {first}: sent={int(sent[first])} "
                f"fetched={int(fetched_flat[first])}",
                flush=True,
            )
            ok = False
        else:
            print(
                f"PASS: {sent.numel()} token ids match element-wise",
                flush=True,
            )

    for name in (args.aux_feature, args.last_hidden_feature):
        meta = status_features.get(name)
        if meta is None:
            continue
        shape = meta.get("shape") or []
        if len(shape) >= 2 and int(shape[1]) != len(token_ids):
            print(
                f"WARNING: {name} shape {shape} second dim != {len(token_ids)}",
                flush=True,
            )

    if args.cleanup:
        for name in status_features:
            reader.remove_quiet(_feature_key(args.store_id, sample_id, args.gen, name))
        reader.remove_quiet(status_name)
        print("cleanup: removed sample feature objects and status", flush=True)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
