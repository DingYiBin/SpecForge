#!/usr/bin/env python3
"""Compare the draft weights saved by SpecForge against the source checkpoint.

The `[warmstart] loaded=N missing=0` line only proves that every model key was
mapped and copied; it does not prove the copied values, the expert-group key
remap, or the int8/fp8 dequantisation are right.  This script reads the
`draft_state_dict` of a saved ``training_state.pt`` and compares each ``mtp.*``
tensor with the corresponding tensor in the source HF checkpoint.

Run it in the SpecForge environment on the training node:

    # post-load dump (preferred: exact check, diff must be 0)
    python tools/scripts/check_dsv41_warmstart_weights.py \
        --saved-state /share/d00646319/dsv41-windowed/warmstart-dump.pt \
        --model-path /mnt/paas/kubernetes/kubelet/tmpModel/DeepSeek-V4.1-Flash-1214-w4a8-wo_b_w8

    # or an existing training checkpoint (after a few optimizer steps)
    python tools/scripts/check_dsv41_warmstart_weights.py \
        --saved-state /share/.../<run_id>-latest/training_state.pt \
        --model-path /mnt/paas/kubernetes/kubelet/tmpModel/DeepSeek-V4.1-Flash-1214-w4a8-wo_b_w8

Notes
- For a post-load dump (SPECFORGE_DUMP_WARMSTART_WEIGHTS, taken right after the
  warm start and before any optimizer step) every bf16/fp32 tensor must match
  its source tensor *exactly* (diff 0), because the loader only does a
  shape-checked copy and no dequantisation.  For a training_state.pt the
  weights moved a few steps, so diff is roughly lr (1e-5) plus bf16 rounding.
  A mis-loaded tensor shows a difference comparable to its own standard
  deviation (ratio ~ O(1)), not ~1e-5.
- int8/fp8 source tensors are dequantised with the same helpers the loader
  used, so their comparison is a consistency check of the saved copy; the
  dtype/companion-key report is what tells you whether the checkpoint's quant
  format is one the loader understands (it only looks for ``.scale``).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

INDEX_FILE = "model.safetensors.index.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--saved-state",
        "--training-state",
        dest="saved_state",
        required=True,
        help=(
            "either the SPECFORGE_DUMP_WARMSTART_WEIGHTS dump (post-load, "
            "expected diff == 0) or a training_state.pt (after optimizer steps)"
        ),
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help=(
            "expert group size used when the model was built; must match "
            "training config model.moe_train_group_size. Default: infer from "
            "the saved expert_groups.*.experts.* keys"
        ),
    )
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument(
        "--dtype",
        default=None,
        help="only compare saved tensors of this dtype (e.g. bfloat16)",
    )
    return parser.parse_args()


def _category(key: str) -> str:
    if "markov" in key or "confidence_head" in key:
        return "markov/confidence"
    if "main_proj" in key or "main_norm" in key:
        return "main_proj/norm"
    if "hc_" in key:
        return "mhc(hc_*)"
    if "experts" in key and "shared" not in key:
        return "ffn.experts"
    if "shared_experts" in key:
        return "ffn.shared"
    if ".ffn." in key:
        return "ffn.other"
    if ".attn." in key:
        return "attn"
    if key.endswith("norm.weight") or ".norm." in key:
        return "norm"
    return "other"


def main() -> int:
    args = _parse_args()
    import torch
    from safetensors import safe_open

    from specforge.modeling.draft.deepseek_v4_dspark import (
        _dequantize_fp4,
        _dequantize_fp8,
        build_ckpt_to_model_key_map,
    )

    index_path = os.path.join(args.model_path, INDEX_FILE)
    with open(index_path, encoding="utf-8") as stream:
        weight_map = json.load(stream).get("weight_map", {})
    ckpt_keys = set(weight_map)

    try:
        state = torch.load(
            args.saved_state,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        state = torch.load(
            args.saved_state, map_location="cpu", weights_only=True
        )
    draft = state.get("draft_state_dict")
    if not isinstance(draft, dict) or not draft:
        raise SystemExit(f"{args.saved_state} has no draft_state_dict")
    saved = {k: v for k, v in draft.items() if k.startswith("mtp.")}
    if not saved:
        raise SystemExit(
            "draft_state_dict has no mtp.* tensors; first keys: "
            + ", ".join(list(draft)[:8])
        )
    if args.dtype:
        wanted = getattr(torch, args.dtype)
        saved = {k: v for k, v in saved.items() if v.dtype == wanted}
    print(f"saved mtp tensors: {len(saved)}"
          + (f" (dtype={args.dtype})" if args.dtype else ""))
    saved_dtypes = collections.Counter(str(v.dtype) for v in saved.values())
    print("saved dtype histogram:", dict(saved_dtypes))

    group_size = args.group_size
    if group_size is None:
        pattern = re.compile(r"\.expert_groups\.(\d+)\.experts\.(\d+)\.")
        groups: dict[int, set[int]] = {}
        for key in saved:
            match = pattern.search(key)
            if match:
                groups.setdefault(int(match.group(1)), set()).add(
                    int(match.group(2))
                )
        if groups:
            group_size = max(len(expert_ids) for expert_ids in groups.values())
            print(
                f"inferred moe_train_group_size={group_size} "
                f"({len(groups)} expert groups in saved state)"
            )
        else:
            group_size = 32
            print("no expert_groups keys found; using moe_train_group_size=32")

    model_keys = set(saved)
    key_map = build_ckpt_to_model_key_map(model_keys, ckpt_keys, group_size)
    missing = sorted(model_keys - set(key_map))
    if missing:
        print(f"!! {len(missing)} model keys have no source key, e.g. {missing[:5]}")
        if any("expert_groups" in key for key in missing):
            print(
                "   hint: many expert_groups keys unmapped -> the model's "
                "moe_train_group_size differs from this group_size; the "
                "training config sets model.moe_train_group_size (this repo's "
                "windowed recipe uses 16)."
            )
    print(f"mapped {len(key_map)}/{len(model_keys)} model keys to checkpoint keys")

    # Which quant companion keys does the source checkpoint actually use?
    companion_suffixes = (".scale", ".weight_scale", ".weight_scale_inv",
                          ".weight_offset", ".scale_bias")
    source_dtypes = collections.Counter()
    companions = collections.Counter()
    selected_companion = {}
    for mk, ck in key_map.items():
        stem = ck[: -len(".weight")] if ck.endswith(".weight") else None
        if stem is None:
            continue
        for suffix in companion_suffixes:
            name = stem + suffix
            if name in weight_map:
                companions[suffix] += 1
                selected_companion[mk] = (name, suffix)
                break
    print("companion quant keys in source:", dict(companions) or "none")

    # Load source tensors shard by shard to bound memory.
    by_shard = collections.defaultdict(list)
    for mk, ck in key_map.items():
        shard = weight_map[ck]
        by_shard[shard].append((mk, ck))
        companion = selected_companion.get(mk)
        if companion is not None:
            by_shard[weight_map[companion[0]]].append((None, companion[0]))

    # Per-category aggregation.
    stats = collections.defaultdict(
        lambda: {"n": 0, "max_diff": 0.0, "max_ratio": 0.0, "worst": ""}
    )
    rows = []
    quantized = collections.Counter()
    nonquant_rows = []
    for shard, pairs in by_shard.items():
        loaded_here = {}
        with safe_open(
            os.path.join(args.model_path, shard), framework="pt", device="cpu"
        ) as handle:
            available = set(handle.keys())
            for mk, ck in pairs:
                if ck in available:
                    loaded_here[ck] = handle.get_tensor(ck)
        for mk, ck in pairs:
            if mk is None:
                continue
            ref = loaded_here.get(ck)
            if ref is None:
                print(f"!! missing source tensor {ck} ({ck not in weight_map})")
                continue
            source_dtypes[str(ref.dtype)] += 1
            companion = selected_companion.get(mk)
            companion_key = companion[0] if companion else None
            companion_suffix = companion[1] if companion else None
            used_quant = None
            if ref.dtype == torch.int8 and companion_suffix == ".scale":
                scale = loaded_here.get(companion_key)
                if scale is None:
                    print(f"!! int8 {ck} has no readable scale {companion_key}")
                    continue
                ref = _dequantize_fp4(ref, scale, saved[mk].dtype)
                used_quant = "fp4"
            elif ref.dtype == torch.float8_e4m3fn and companion_key:
                if companion_suffix not in (".scale", ".weight_scale_inv",
                                            ".weight_scale"):
                    print(
                        f"!! fp8 tensor {ck} has unsupported companion "
                        f"{companion_key!r}"
                    )
                    continue
                scale = loaded_here.get(companion_key)
                if scale is None:
                    print(f"!! fp8 {ck} has no readable scale {companion_key}")
                    continue
                ref = _dequantize_fp8(ref, scale, saved[mk].dtype)
                used_quant = "fp8"
            elif ref.dtype == torch.int8:
                print(
                    f"!! int8 tensor {ck} has companion={companion!r} "
                    "(SpecForge loader only understands .scale as packed fp4)"
                )
                continue

            got = saved[mk].float()
            reference = ref.float()
            if tuple(got.shape) != tuple(reference.shape):
                print(
                    f"!! shape mismatch {mk}: saved={tuple(got.shape)} "
                    f"source={tuple(reference.shape)}"
                )
                continue
            diff = (got - reference).abs()
            max_diff = float(diff.max()) if diff.numel() else 0.0
            mean_diff = float(diff.mean()) if diff.numel() else 0.0
            absmax = float(reference.abs().max()) if reference.numel() else 0.0
            saved_std = float(got.std(unbiased=False)) if got.numel() > 1 else 0.0
            ref_std = (
                float(reference.std(unbiased=False))
                if reference.numel() > 1
                else 0.0
            )
            ratio = max_diff / max(absmax, 1e-12)
            cat = _category(mk)
            entry = stats[cat]
            entry["n"] += 1
            if max_diff > entry["max_diff"]:
                entry["max_diff"] = max_diff
                entry["max_ratio"] = ratio
                entry["worst"] = mk
            if used_quant:
                quantized[used_quant] += 1
            row = (
                mk, cat, used_quant, max_diff, mean_diff, ratio,
                saved_std, ref_std,
            )
            rows.append(row)
            if not used_quant:
                nonquant_rows.append(row)

    print("source mtp dtypes:", dict(source_dtypes))
    print("dequantised for comparison:", dict(quantized) or "none")
    print()
    print(
        f"{'category':<18}{'n':>5}{'max_diff':>12}{'ratio':>9}  worst key"
    )
    for cat in sorted(stats):
        entry = stats[cat]
        print(
            f"{cat:<18}{entry['n']:>5}{entry['max_diff']:>12.4g}"
            f"{entry['max_ratio']:>9.4g}  {entry['worst']}"
        )

    print()
    print("largest non-quantised differences (saved vs source):")
    for row in sorted(nonquant_rows, key=lambda r: -r[3])[: args.top]:
        (
            mk, cat, _q, max_diff, mean_diff, ratio, sstd, rstd,
        ) = row
        print(
            f"  {mk:<70} diff={max_diff:.3g} mean={mean_diff:.3g} "
            f"ratio={ratio:.2g} std saved/source={sstd:.3g}/{rstd:.3g}"
        )

    key_stats = (
        "mtp.0.main_proj.weight",
        "mtp.0.main_norm.weight",
        "mtp.2.norm.weight",
        "mtp.2.markov_head.markov_w1.weight",
        "mtp.2.markov_head.markov_w2.weight",
        "mtp.0.hc_attn_fn",
        "mtp.0.hc_ffn_fn",
        "mtp.0.attn.attn_sink",
    )
    print()
    print("representative saved-tensor statistics:")
    for key in key_stats:
        value = saved.get(key)
        if value is None:
            print(f"  {key}: not in draft_state_dict")
            continue
        x = value.float()
        print(
            f"  {key}: dtype={value.dtype} shape={tuple(value.shape)} "
            f"std={float(x.std(unbiased=False)) if x.numel() > 1 else 0.0:.4g} "
            f"absmax={float(x.abs().max()):.4g} "
            f"zeros={float((x == 0).float().mean()):.3f}"
        )

    print()
    print(
        "verdict: a post-load dump must show diff=0 everywhere. ratios near 1 "
        "mean the tensor was replaced by a different value; small ratios "
        "(bf16/fp32 roughly <=1e-2) are consistent with optimizer steps plus "
        "rounding for a training_state.pt."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
