#!/usr/bin/env python3
# coding=utf-8
"""Separate DeepSeek-V4.1 ``mtp.*`` weights from a quantized model export.

The w4a8 (and similar) model exports scatter the DSpark draft tensors across
many ``quant_model_weights-*.safetensors`` shards, mixed with target layers.
That makes replacing the draft after training awkward.  This script writes a
new model directory where:

* every non-``mtp.`` tensor stays in its original shard name (shards that
  contained trainable draft tensors are rewritten without them);
* every ``mtp.`` tensor that SpecForge produces lives in one dedicated
  ``mtp.safetensors`` file, so replacing the trained draft later is a
  one-file copy.  The five base-only ``mtp.*`` keys (draft embed/head leaves
  and ``ffn.gate.bias_vl``) stay with the base model;
* the weight index is rewritten and written under both the standard
  ``model.safetensors.index.json`` name and the source quant index name;
* all non-weight files (config, tokenizer, ``quant_model_description.json``,
  ``optional/quarot.safetensors``, engram tables, ...) are carried over.

Optionally pass ``--trained-checkpoint`` to put weights from a SpecForge
training checkpoint into the dedicated draft shards while building the output.
The training checkpoint may still use the grouped
``expert_groups.<g>.experts.<e>`` layout and ``markov_head.markov_w1/w2``
spellings; this script flattens and renames them to match the base index.

Example:
    python tools/scripts/repack_dsv41_draft_weights.py \\
        --model-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-wo_b_w8 \\
        --output-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split

    # after training, write trained draft into the dedicated shards:
    python tools/scripts/repack_dsv41_draft_weights.py \\
        --model-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split \\
        --output-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-trained \\
        --trained-checkpoint /share/.../run-smoke-.../dsv4.1-...-latest
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

import torch
from safetensors.torch import load_file, save_file


INDEX_NAMES = (
    "model.safetensors.index.json",
    "quant_model_weights.safetensors.index.json",
)
DEFAULT_PREFIX = "mtp."
WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
_REAP_GROUP = re.compile(r"\.expert_groups\.(\d+)\.experts\.(\d+)\.")
_LEAF_KEY = re.compile(r"^mtp\.\d+\.(?:embed|head)\.weight$")
_BIAS_VL_KEY = re.compile(r"^mtp\.\d+\.ffn\.gate\.bias_vl$")


def _base_only_mtp_key(key: str) -> bool:
    """True for mtp keys that training does not own.

    SpecForge's DeepseekV4DSparkDraftModel state has no embed/head leaves and
    ignores the V4.1 ``ffn.gate.bias_vl`` parameter, so its checkpoints carry
    1221 of the base export's 1226 mtp keys.
    """
    return bool(_LEAF_KEY.match(key) or _BIAS_VL_KEY.match(key))


def _parse_size(text: str) -> int:
    value = text.strip().lower()
    multipliers = {
        "b": 1,
        "kb": 1024,
        "kib": 1024,
        "mb": 1024**2,
        "mib": 1024**2,
        "gb": 1024**3,
        "gib": 1024**3,
    }
    for suffix, multiplier in sorted(multipliers.items(), key=lambda p: -len(p[0])):
        if value.endswith(suffix):
            return int(float(value[: -len(suffix)]) * multiplier)
    return int(value)


def _source_index(model_dir: Path, requested: Optional[str]) -> Path:
    if requested:
        path = model_dir / requested
        if not path.is_file():
            raise FileNotFoundError(f"index file not found: {path}")
        return path
    for name in INDEX_NAMES:
        path = model_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        "no weight index found in "
        f"{model_dir}; expected one of {', '.join(INDEX_NAMES)}"
    )


def _load_index(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        index = json.load(handle)
    if not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"{path} does not contain a weight_map")
    return index


def _load_trained_state(checkpoint: str) -> Dict[str, torch.Tensor]:
    """Return the checkpoint's draft tensors, keyed by ``mtp.*`` names."""
    path = checkpoint
    if path.startswith("file://"):
        path = path[len("file://") :]
    path_obj = Path(path)
    state_file: Optional[Path] = None
    if path_obj.is_file():
        state_file = path_obj
    elif (path_obj / "training_state.pt").is_file():
        state_file = path_obj / "training_state.pt"
    else:
        latest = sorted(
            link
            for link in path_obj.glob("*-latest")
            if (link.resolve() / "training_state.pt").is_file()
        )
        if len(latest) > 1:
            raise ValueError(
                f"{checkpoint!r} has several runs; pass an explicit *-step* "
                "checkpoint directory"
            )
        if latest:
            state_file = latest[0].resolve() / "training_state.pt"
        else:
            steps = []
            for candidate in path_obj.glob("*-step*"):
                match = re.search(r"-step(\d+)$", candidate.name)
                if match and (candidate / "training_state.pt").is_file():
                    steps.append((int(match.group(1)), candidate))
            if steps:
                state_file = max(steps)[1] / "training_state.pt"
    if state_file is None:
        raise FileNotFoundError(
            f"{checkpoint!r} is not a training_state.pt, checkpoint directory, "
            "or output dir with a {run_id}-latest pointer"
        )
    state = torch.load(
        str(state_file), map_location="cpu", weights_only=False
    )
    draft = state.get("draft_state_dict")
    if not isinstance(draft, dict) or not draft:
        raise ValueError(f"{state_file} has no draft_state_dict")
    tensors: Dict[str, torch.Tensor] = {}
    for key, value in draft.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        key = key.removeprefix("draft_model.")
        if key.startswith("mtp."):
            tensors[key] = value
    if not tensors:
        raise ValueError(f"{state_file} has no mtp.* tensors")
    return tensors


def _infer_group_size(keys: Iterable[str]) -> Optional[int]:
    groups: Dict[int, Set[int]] = defaultdict(set)
    for key in keys:
        match = _REAP_GROUP.search(key)
        if match:
            groups[int(match.group(1))].add(int(match.group(2)))
    if not groups:
        return None
    return max(len(local) for local in groups.values())


def _flatten_trained_keys(
    tensors: Dict[str, torch.Tensor],
    base_keys: Set[str],
) -> Dict[str, torch.Tensor]:
    group_size = _infer_group_size(tensors)
    result: Dict[str, torch.Tensor] = {}
    for key, value in tensors.items():
        if group_size is not None and ".expert_groups." in key:
            parts = key.split(".")
            gidx = parts.index("expert_groups")
            expert_id = int(parts[gidx + 1]) * group_size + int(parts[gidx + 3])
            key = ".".join(
                parts[:gidx] + ["experts", str(expert_id)] + parts[gidx + 4 :]
            )
        if key not in base_keys:
            for old, new in (
                (".markov_head.markov_w1.", ".markov_head.embed."),
                (".markov_head.markov_w2.", ".markov_head.head."),
                (".markov_head.embed.", ".markov_head.markov_w1."),
                (".markov_head.head.", ".markov_head.markov_w2."),
            ):
                candidate = key.replace(old, new)
                if candidate in base_keys:
                    key = candidate
                    break
        result[key] = value
    return result


def _link_or_copy(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, target)
        return
    if mode in ("auto", "hardlink"):
        try:
            os.link(source, target)
            return
        except OSError:
            if mode == "hardlink":
                raise
    if mode in ("auto", "symlink"):
        os.symlink(os.path.abspath(source), target)
        return
    raise ValueError(f"unknown link mode: {mode}")


def _copy_non_weight_files(
    model_dir: Path,
    output_dir: Path,
    handled: Set[str],
    index_names: Set[str],
) -> None:
    for root, _dirs, files in os.walk(model_dir):
        root_path = Path(root)
        for name in files:
            source = root_path / name
            rel = source.relative_to(model_dir).as_posix()
            if rel in handled or rel in index_names:
                continue
            target = output_dir / rel
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in WEIGHT_SUFFIXES:
                _link_or_copy(source, target, "copy")
            else:
                shutil.copy2(source, target)


def _write_indexes(
    output_dir: Path,
    source_index: Dict[str, Any],
    weight_map: Dict[str, str],
    source_index_names: Set[str],
) -> None:
    index = dict(source_index)
    index["weight_map"] = weight_map
    names = set(source_index_names)
    names.update(INDEX_NAMES)
    for name in sorted(names):
        with (output_dir / name).open("w", encoding="utf-8") as handle:
            json.dump(index, handle, indent=2, sort_keys=True)
            handle.write("\n")


def _require_output_is_separate(model_dir: Path, output_dir: Path) -> None:
    if model_dir == output_dir:
        raise ValueError("--model-dir and --output-dir must differ")
    if output_dir.is_relative_to(model_dir):
        raise ValueError("--output-dir must not be inside --model-dir")
    if model_dir.is_relative_to(output_dir):
        raise ValueError("--model-dir must not be inside --output-dir")


def repack(
    *,
    model_dir: str,
    output_dir: str,
    index_name: Optional[str],
    prefix: str,
    max_mtp_shard_bytes: int,
    mtp_file_name: str,
    mtp_file_mode: str,
    link_mode: str,
    trained_checkpoint: Optional[str],
    overwrite: bool,
) -> None:
    source = Path(model_dir).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {source}")
    _require_output_is_separate(source, target)
    if target.exists():
        if not overwrite:
            raise FileExistsError(
                f"{target} already exists; pass --overwrite to replace it"
            )
        shutil.rmtree(target)
    target.mkdir(parents=True)

    index_path = _source_index(source, index_name)
    source_index = _load_index(index_path)
    source_weight_map = dict(source_index["weight_map"])
    source_index_names = {index_path.name}

    mtp_keys = {key for key in source_weight_map if key.startswith(prefix)}
    if not mtp_keys:
        raise ValueError(f"index contains no {prefix!r} tensors: {index_path}")
    base_keys = set(source_weight_map) - mtp_keys
    move_keys = (
        set(mtp_keys)
        if mtp_file_mode == "all"
        else {key for key in mtp_keys if not _base_only_mtp_key(key)}
    )
    if not move_keys:
        raise ValueError("no trainable mtp keys selected for the draft file")

    # Make sure every shard referenced by the index is actually present before
    # touching the output directory.
    missing = sorted(
        {
            shard
            for shard in source_weight_map.values()
            if not (source / shard).is_file()
        }
    )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} shard(s) referenced by the index are missing: "
            + ", ".join(missing[:10])
        )

    trained: Dict[str, torch.Tensor] = {}
    if trained_checkpoint:
        trained = _load_trained_state(trained_checkpoint)
        trained = _flatten_trained_keys(trained, set(source_weight_map))
        unknown = sorted(set(trained) - set(source_weight_map))
        if unknown:
            raise ValueError(
                "trained checkpoint has mtp keys absent from the base index: "
                + ", ".join(unknown[:20])
            )
        extra = sorted(set(trained) - move_keys)
        if extra:
            print(
                f"note: {len(extra)} trained mtp key(s) were classified as "
                f"base-only; moving them into the draft file as well: "
                f"{extra[:5]}"
            )
            move_keys.update(extra)
        print(
            f"trained mtp tensors: {len(trained)} "
            f"(base keeps {len(mtp_keys) - len(move_keys)} untouched)"
        )

    keys_by_shard: Dict[str, Set[str]] = defaultdict(set)
    for key, shard in source_weight_map.items():
        keys_by_shard[shard].add(key)

    affected = {
        shard
        for key, shard in source_weight_map.items()
        if key in move_keys
    }
    handled: Set[str] = set()
    mtp_shard_map: Dict[str, str] = {}
    mtp_tensors: Dict[str, torch.Tensor] = {}
    mtp_shard_index = 0
    mtp_bytes = 0
    total_mtp_tensors = 0

    def flush_mtp() -> None:
        nonlocal mtp_tensors, mtp_shard_index, mtp_bytes
        if not mtp_tensors:
            return
        mtp_shard_index += 1
        if max_mtp_shard_bytes <= 0:
            name = mtp_file_name
        else:
            name = f"mtp-{mtp_shard_index:05d}.safetensors"
        save_file(
            mtp_tensors,
            str(target / name),
            metadata={"format": "pt"},
        )
        for key in mtp_tensors:
            mtp_shard_map[key] = name
        mtp_tensors = {}
        mtp_bytes = 0

    # Copy/repoint untouched shards first.
    for shard in sorted(set(source_weight_map.values())):
        if shard in affected:
            continue
        _link_or_copy(source / shard, target / shard, link_mode)
        handled.add(shard)

    # Rewrite shards that mixed draft and target tensors.
    for shard in sorted(affected):
        source_shard = source / shard
        tensors = load_file(str(source_shard), device="cpu")
        expected = keys_by_shard[shard]
        actual = set(tensors)
        if actual != expected:
            missing = sorted(expected - actual)
            unexpected = sorted(actual - expected)
            raise ValueError(
                f"shard {shard} does not match the index: missing={missing[:10]} "
                f"unexpected={unexpected[:10]}"
            )
        base_tensors = {
            key: value
            for key, value in tensors.items()
            if key not in move_keys
        }
        if base_tensors:
            out_path = target / shard
            out_path.parent.mkdir(parents=True, exist_ok=True)
            save_file(base_tensors, str(out_path), metadata={"format": "pt"})
        handled.add(shard)

        for key in sorted(key for key in tensors if key in move_keys):
            original = tensors.pop(key)
            replacement = trained.get(key)
            if replacement is not None:
                replacement = replacement.detach().cpu().contiguous()
                if not original.is_floating_point():
                    raise ValueError(
                        f"base draft tensor {key} is not floating-point "
                        f"({original.dtype}); requantization is not supported"
                    )
                if tuple(replacement.shape) != tuple(original.shape):
                    raise ValueError(
                        f"trained {key} shape {tuple(replacement.shape)} "
                        f"does not match base shape {tuple(original.shape)}"
                    )
                value = replacement.to(dtype=original.dtype)
            else:
                value = original
            size = value.numel() * value.element_size()
            if (
                max_mtp_shard_bytes > 0
                and mtp_tensors
                and mtp_bytes + size > max_mtp_shard_bytes
            ):
                flush_mtp()
            mtp_tensors[key] = value
            mtp_bytes += size
            total_mtp_tensors += 1
        del tensors
        del base_tensors

    flush_mtp()
    if total_mtp_tensors != len(move_keys):
        raise RuntimeError(
            f"internal error: wrote {total_mtp_tensors} trainable mtp tensors, "
            f"expected {len(move_keys)}"
        )

    new_weight_map = {
        key: mtp_shard_map[key] if key in move_keys else source_weight_map[key]
        for key in source_weight_map
    }

    _copy_non_weight_files(
        source,
        target,
        handled=handled,
        index_names=source_index_names
        | set(INDEX_NAMES)
        | {path.name for path in source.glob("*.index.json")},
    )
    _write_indexes(
        target,
        source_index,
        new_weight_map,
        source_index_names | set(INDEX_NAMES),
    )

    print(f"source model : {source}")
    print(f"output model : {target}")
    print(f"source index : {index_path.name}")
    print(f"mtp tensors  : {len(mtp_keys)}")
    print(f"draft-file keys: {len(move_keys)}")
    print(f"draft files  : {mtp_shard_index}")
    print(f"rewritten shards: {len(affected)}")
    print("indexes      : " + ", ".join(sorted(set(INDEX_NAMES) | source_index_names)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--index-name",
        default=None,
        help="weight index filename (default: auto-detect model.safetensors.index.json / "
        "quant_model_weights.safetensors.index.json)",
    )
    parser.add_argument("--mtp-prefix", default=DEFAULT_PREFIX)
    parser.add_argument(
        "--max-mtp-shard-size",
        default="0",
        type=_parse_size,
        help="maximum size of each dedicated mtp shard; 0 (default) writes "
        "all trainable mtp tensors to one --mtp-file-name file",
    )
    parser.add_argument(
        "--mtp-file-name",
        default="mtp.safetensors",
        help="filename for the single trainable-draft file (default: mtp.safetensors)",
    )
    parser.add_argument(
        "--mtp-file-mode",
        choices=("trainable", "all"),
        default="trainable",
        help="trainable (default) writes only the 1221 mtp keys SpecForge "
        "checkpoints produce; all also moves the base-only draft leaves and "
        "bias_vl keys into the same file",
    )
    parser.add_argument(
        "--link-mode",
        choices=("auto", "copy", "hardlink", "symlink"),
        default="auto",
        help="how to place untouched shards in the output directory; "
        "auto hardlinks and falls back to symlinks across filesystems",
    )
    parser.add_argument(
        "--trained-checkpoint",
        default=None,
        help="SpecForge run dir, *-stepN dir, or training_state.pt whose "
        "mtp.* tensors replace the base draft tensors",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    repack(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        index_name=args.index_name,
        prefix=args.mtp_prefix,
        max_mtp_shard_bytes=args.max_mtp_shard_size,
        mtp_file_name=args.mtp_file_name,
        mtp_file_mode=args.mtp_file_mode,
        link_mode=args.link_mode,
        trained_checkpoint=args.trained_checkpoint,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
