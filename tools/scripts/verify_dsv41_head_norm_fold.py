#!/usr/bin/env python3
"""Check whether a w4a8 DeepSeek-V4.1 checkpoint folded the final RMSNorm into lm_head.

Hypothesis under test
---------------------
The target model computes

    logits = head @ (norm.weight * h / rms(h))

The w4a8 checkpoint stores the target final ``norm.weight`` as all ones and a
smaller ``head.weight``.  If the conversion folded that RMSNorm into the
columns of ``lm_head``, then per output-input column j

    head_conv[:, j] == head_orig[:, j] * norm_orig.weight[j]        (1)

and the target logits are unchanged (which matches the healthy teacher CE).

DSpark drafts must use the *same* lm_head, but their own final norm is
``mtp.2.norm.weight``, which the conversion did not rescale.  With
``head_conv = head_orig * diag(g)`` the draft base logits become

    head_conv @ (draft_norm * h / rms) = head_orig @ diag(g * draft_norm) h / rms

so the draft base logits shrink by the target norm factor g while the Markov
head bias is untouched.  The draft then becomes Markov-dominated and its CE
approaches the markov-only bigram CE.

This script checks (1) elementwise, checks whether the draft norms changed
between the two checkpoints, and quantifies the resulting draft base-logit vs
Markov-bias balance.  It only reads tensors and changes nothing.

Run in the SpecForge environment:

    python tools/scripts/verify_dsv41_head_norm_fold.py \
        --original-dir /model/open-source/DeepSeek-V4.1-Flash-1214 \
        --converted-dir /mnt/paas/kubernetes/kubelet/tmpModel/DeepSeek-V4.1-Flash-1214-w4a8-wo_b_w8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict

import torch
from safetensors import safe_open

INDEX_FILE = "model.safetensors.index.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", required=True)
    parser.add_argument("--converted-dir", required=True)
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=8192,
        help="lm_head rows read per chunk (keeps peak memory bounded)",
    )
    parser.add_argument("--head-key", default="head.weight")
    parser.add_argument("--embed-key", default="embed.weight")
    parser.add_argument("--norm-key", default="norm.weight")
    parser.add_argument("--draft-norm-key", default="mtp.2.norm.weight")
    parser.add_argument(
        "--markov-embed-key", default="mtp.2.markov_head.embed.weight"
    )
    parser.add_argument(
        "--markov-head-key", default="mtp.2.markov_head.head.weight"
    )
    return parser.parse_args()


def _load_index(model_dir: str) -> dict:
    path = os.path.join(model_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path}")
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise SystemExit(f"{path} has no weight_map")
    return weight_map


def _load_tensor(model_dir: str, weight_map: dict, key: str) -> torch.Tensor:
    shard = weight_map.get(key)
    if shard is None:
        raise KeyError(f"{key!r} is not in {model_dir}/{INDEX_FILE}")
    path = os.path.join(model_dir, shard)
    with safe_open(path, framework="pt", device="cpu") as handle:
        if key not in handle.keys():
            raise KeyError(f"{key!r} is not in shard {path}")
        return handle.get_tensor(key)


def _iter_rows(
    model_dir: str, weight_map: dict, key: str, chunk_rows: int
):
    """Yield [rows, cols] float32 chunks of a 2-D tensor."""
    shard = weight_map.get(key)
    if shard is None:
        raise KeyError(f"{key!r} is not in {model_dir}/{INDEX_FILE}")
    path = os.path.join(model_dir, shard)
    with safe_open(path, framework="pt", device="cpu") as handle:
        try:
            sl = handle.get_slice(key)
        except (AttributeError, TypeError):
            sl = None
        if sl is not None:
            rows = int(sl.get_shape()[0])
            for start in range(0, rows, chunk_rows):
                yield sl[start : start + chunk_rows].float()
            return
        tensor = handle.get_tensor(key)
        for start in range(0, tensor.shape[0], chunk_rows):
            yield tensor[start : start + chunk_rows].float()


def _slice_meta(model_dir: str, weight_map: dict, key: str):
    """(dtype, shape) of a tensor without materializing it."""
    shard = weight_map.get(key)
    if shard is None:
        raise KeyError(f"{key!r} is not in {model_dir}/{INDEX_FILE}")
    path = os.path.join(model_dir, shard)
    with safe_open(path, framework="pt", device="cpu") as handle:
        try:
            sl = handle.get_slice(key)
        except (AttributeError, TypeError):
            tensor = handle.get_tensor(key)
            return tensor.dtype, tuple(tensor.shape)
        shape = tuple(sl.get_shape())
        # Read one row to get the torch dtype (get_dtype may return a short
        # safetensors tag like "F32").
        dtype = sl[0:1].dtype
        return dtype, shape


def _read_rows(
    model_dir: str,
    weight_map: dict,
    key: str,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Read a [rows, cols] float32 row slice of a 2-D tensor."""
    shard = weight_map.get(key)
    if shard is None:
        raise KeyError(f"{key!r} is not in {model_dir}/{INDEX_FILE}")
    path = os.path.join(model_dir, shard)
    with safe_open(path, framework="pt", device="cpu") as handle:
        try:
            sl = handle.get_slice(key)
            rows = int(sl.get_shape()[0])
            stop = min(stop, rows)
            return sl[start:stop].float()
        except (AttributeError, TypeError):
            tensor = handle.get_tensor(key)
            return tensor[start:stop].float()


def _draft_leaf_keys(weight_map: dict) -> tuple[list[str], list[str]]:
    """``mtp.<first>.embed.weight`` / ``mtp.<last>.head.weight`` of a QuaRot export."""
    embed = []
    head = []
    for key in weight_map:
        match = re.fullmatch(r"mtp\.(\d+)\.embed\.weight", key)
        if match:
            embed.append((int(match.group(1)), key))
            continue
        match = re.fullmatch(r"mtp\.(\d+)\.head\.weight", key)
        if match:
            head.append((int(match.group(1)), key))
    embed.sort()
    head.sort()
    return [key for _, key in embed], [key for _, key in head]


def _describe(name: str, tensor: torch.Tensor) -> str:
    x = tensor.detach().float().reshape(-1)
    return (
        f"{name}: dtype={tensor.dtype} shape={tuple(tensor.shape)} "
        f"mean={float(x.mean()):.6g} std={float(x.std(unbiased=False)):.6g} "
        f"rms={float(x.pow(2).mean().sqrt()):.6g} "
        f"min={float(x.min()):.6g} max={float(x.max()):.6g}"
    )


def _markov_sigma(embed: torch.Tensor, head: torch.Tensor) -> float:
    """RMS of the Markov bigram bias over a random previous token and vocab."""
    e = embed.double()
    h = head.double()
    if e.ndim != 2 or h.ndim != 2 or e.shape[1] != h.shape[1]:
        raise ValueError(
            f"unexpected markov shapes embed={tuple(e.shape)} head={tuple(h.shape)}"
        )
    column_var = e.pow(2).mean(dim=0)  # [rank]
    return float(((h.pow(2) * column_var).sum(dim=1).mean()).sqrt())


def main() -> int:
    args = _parse_args()
    original_dir = os.path.abspath(os.path.expanduser(args.original_dir))
    converted_dir = os.path.abspath(os.path.expanduser(args.converted_dir))
    print(f"original : {original_dir}")
    print(f"converted: {converted_dir}")
    wm_orig = _load_index(original_dir)
    wm_conv = _load_index(converted_dir)

    # ---- 1. target final RMSNorm ------------------------------------
    print("\n[1] target final RMSNorm weight")
    norm_orig = _load_tensor(original_dir, wm_orig, args.norm_key)
    norm_conv = _load_tensor(converted_dir, wm_conv, args.norm_key)
    print("  " + _describe("original", norm_orig))
    print("  " + _describe("converted", norm_conv))
    g = norm_orig.double().reshape(-1)
    n = norm_conv.double().reshape(-1)
    if g.numel() != n.numel():
        raise SystemExit(
            f"norm width mismatch: original={g.numel()} converted={n.numel()}"
        )
    ones_deviation = float((n - 1.0).abs().max())

    # ---- 2. lm_head column scaling -----------------------------------
    print("\n[2] lm_head column scaling: head_conv vs head_orig * norm_orig")
    head_dtype_o, head_shape_o = _slice_meta(
        original_dir, wm_orig, args.head_key
    )
    head_dtype_c, head_shape_c = _slice_meta(
        converted_dir, wm_conv, args.head_key
    )
    print(f"  original head : dtype={head_dtype_o} shape={head_shape_o}")
    print(f"  converted head: dtype={head_dtype_c} shape={head_shape_c}")
    if head_shape_o != head_shape_c:
        raise SystemExit(
            f"head shape mismatch: original={head_shape_o} converted={head_shape_c}"
        )
    width = int(g.numel())
    if len(head_shape_o) != 2 or head_shape_o[1] != width:
        raise SystemExit(
            f"head shape {head_shape_o} does not match norm width {width}"
        )

    dot = torch.zeros(width, dtype=torch.float64)
    energy_orig = torch.zeros(width, dtype=torch.float64)
    energy_conv = torch.zeros(width, dtype=torch.float64)
    rows_total = 0
    max_abs_fold_residual = 0.0
    g_f32 = g.float()
    for ho, hc in zip(
        _iter_rows(original_dir, wm_orig, args.head_key, args.chunk_rows),
        _iter_rows(converted_dir, wm_conv, args.head_key, args.chunk_rows),
    ):
        if ho.shape != hc.shape:
            raise SystemExit(
                f"head chunk shape mismatch: {tuple(ho.shape)} vs {tuple(hc.shape)}"
            )
        rows_total += int(ho.shape[0])
        dot += (ho * hc).sum(dim=0).double()
        energy_orig += (ho * ho).sum(dim=0).double()
        energy_conv += (hc * hc).sum(dim=0).double()
        residual = (hc - ho * g_f32.unsqueeze(0)).abs().max()
        max_abs_fold_residual = max(max_abs_fold_residual, float(residual))
    print(f"  scanned {rows_total} vocab rows x {width} columns")

    # Best per-column scale: head_conv[:, j] ~= alpha[j] * head_orig[:, j]
    alpha = dot / energy_orig.clamp_min(1e-30)
    corr = float(torch.corrcoef(torch.stack([alpha, g]))[0, 1])
    rel_alpha = float(
        (alpha - g).norm() / g.norm().clamp_min(1e-30)
    )
    max_alpha_diff = float((alpha - g).abs().max())
    conv_norm = float(energy_conv.sum())
    resid_sq = (
        conv_norm
        - 2.0 * float((g * dot).sum())
        + float(((g * g) * energy_orig).sum())
    )
    rel_fold_residual = (
        math.sqrt(max(resid_sq, 0.0) / max(conv_norm, 1e-30))
        if conv_norm > 0
        else float("nan")
    )
    rms_alpha = float(alpha.pow(2).mean().sqrt())
    rms_g = float(g.pow(2).mean().sqrt())
    # A single global scalar k (if the conversion folded a scalar RMSNorm
    # factor rather than the per-column weight).
    energy_orig_total = float(energy_orig.sum())
    dot_total = float(dot.sum())
    global_scale = dot_total / max(energy_orig_total, 1e-30)
    global_resid_sq = (
        conv_norm
        - 2.0 * global_scale * dot_total
        + (global_scale * global_scale) * energy_orig_total
    )
    rel_global_residual = math.sqrt(
        max(global_resid_sq, 0.0) / max(conv_norm, 1e-30)
    )
    print(
        f"  alpha (best column scale) vs original norm.weight: "
        f"corr={corr:.6f} rel_rms_diff={rel_alpha:.4g} "
        f"max_abs_diff={max_alpha_diff:.4g}"
    )
    print(
        f"  global scalar fit: k={global_scale:.6g} "
        f"(mean(norm_orig)={float(g.mean()):.6g}) "
        f"relative_residual={rel_global_residual:.4g}"
    )
    print(
        f"  rms(alpha)={rms_alpha:.6g} rms(norm_orig)={rms_g:.6g} "
        f"ratio={rms_alpha / max(rms_g, 1e-30):.6g}"
    )
    print(
        f"  elementwise head_conv - head_orig*norm_orig: "
        f"max_abs={max_abs_fold_residual:.4g} "
        f"relative_norm={rel_fold_residual:.4g}"
    )
    print(
        f"  overall head element RMS ratio conv/orig = "
        f"{math.sqrt(conv_norm / max(float(energy_orig.sum()), 1e-30)):.6g}"
    )

    # ---- 3. which norms changed between checkpoints ------------------
    print("\n[3] all *norm*.weight keys: original vs converted")

    def _norm_keys(weight_map: dict) -> set:
        return {
            key
            for key in weight_map
            if key.endswith(".weight") and "norm" in key
        }

    common = sorted(_norm_keys(wm_orig) & _norm_keys(wm_conv))
    categories: dict[str, dict] = defaultdict(
        lambda: {"same": 0, "changed": 0, "examples": []}
    )
    for key in common:
        try:
            to = _load_tensor(original_dir, wm_orig, key)
            tc = _load_tensor(converted_dir, wm_conv, key)
        except KeyError:
            continue
        if key.startswith("mtp."):
            category = "mtp/draft"
        elif key.startswith(("layers.", "model.layers.")):
            category = "target layers"
        else:
            category = "vision/top-level"
        same = tuple(to.shape) == tuple(tc.shape) and bool(
            torch.equal(to.detach().float(), tc.detach().float())
        )
        entry = categories[category]
        if same:
            entry["same"] += 1
        else:
            entry["changed"] += 1
            if len(entry["examples"]) < 4:
                entry["examples"].append(key)
    for category in sorted(categories):
        entry = categories[category]
        print(
            f"  {category:<16} same={entry['same']:<4} "
            f"changed={entry['changed']:<4} e.g. {entry['examples']}"
        )
    if not common:
        print("  no common norm keys found")

    # ---- 3b. QuaRot draft leaves + rotation check --------------------
    print("\n[3b] QuaRot draft leaves (pre-rotation embed/head)")
    orig_leaf_embed, orig_leaf_head = _draft_leaf_keys(wm_orig)
    conv_leaf_embed, conv_leaf_head = _draft_leaf_keys(wm_conv)
    print(
        f"  original  mtp.* embed/head leaves: "
        f"{orig_leaf_embed} {orig_leaf_head}"
    )
    print(
        f"  converted mtp.* embed/head leaves: "
        f"{conv_leaf_embed} {conv_leaf_head}"
    )
    sample_rows = min(512, rows_total)
    draft_leaf_head_matches = False
    draft_leaf_embed_matches = False

    if conv_leaf_head:
        leaf_key = conv_leaf_head[-1]
        orig_meta = _slice_meta(original_dir, wm_orig, args.head_key)
        leaf_meta = _slice_meta(converted_dir, wm_conv, leaf_key)
        if orig_meta[1] == leaf_meta[1]:
            leaf = _read_rows(
                converted_dir, wm_conv, leaf_key, 0, sample_rows
            )
            orig_head = _read_rows(
                original_dir, wm_orig, args.head_key, 0, sample_rows
            )
            diff = (leaf - orig_head).abs()
            rel = float(
                diff.norm() / orig_head.norm().clamp_min(1e-30)
            )
            max_abs = float(diff.max())
            draft_leaf_head_matches = rel < 1e-4
            print(
                f"  {leaf_key} vs original {args.head_key} "
                f"(first {sample_rows} rows): max_abs={max_abs:.4g} "
                f"rel_norm={rel:.4g} matches={draft_leaf_head_matches}"
            )
        else:
            print(f"  {leaf_key} shape {leaf_meta[1]} != {args.head_key} shape {orig_meta[1]}")

    if conv_leaf_embed:
        leaf_key = conv_leaf_embed[0]
        orig_meta = _slice_meta(original_dir, wm_orig, args.embed_key)
        leaf_meta = _slice_meta(converted_dir, wm_conv, leaf_key)
        if orig_meta[1] == leaf_meta[1]:
            leaf = _read_rows(
                converted_dir, wm_conv, leaf_key, 0, sample_rows
            )
            orig_embed = _read_rows(
                original_dir, wm_orig, args.embed_key, 0, sample_rows
            )
            diff = (leaf - orig_embed).abs()
            rel = float(
                diff.norm() / orig_embed.norm().clamp_min(1e-30)
            )
            max_abs = float(diff.max())
            draft_leaf_embed_matches = rel < 1e-4
            print(
                f"  {leaf_key} vs original {args.embed_key} "
                f"(first {sample_rows} rows): max_abs={max_abs:.4g} "
                f"rel_norm={rel:.4g} matches={draft_leaf_embed_matches}"
            )
        else:
            print(f"  {leaf_key} shape {leaf_meta[1]} != {args.embed_key} shape {orig_meta[1]}")

    if args.embed_key in wm_orig and args.embed_key in wm_conv:
        conv_embed = _read_rows(
            converted_dir, wm_conv, args.embed_key, 0, sample_rows
        )
        orig_embed = _read_rows(
            original_dir, wm_orig, args.embed_key, 0, sample_rows
        )
        diff = (conv_embed - orig_embed).abs()
        rel = float(diff.norm() / orig_embed.norm().clamp_min(1e-30))
        ratio = conv_embed.norm(dim=1) / orig_embed.norm(dim=1).clamp_min(1e-30)
        print(
            f"  converted target {args.embed_key} vs original "
            f"(first {sample_rows} rows): max_abs={float(diff.max()):.4g} "
            f"rel_norm={rel:.4g} row_norm_ratio mean/std="
            f"{float(ratio.mean()):.5g}/{float(ratio.std(unbiased=False)):.3g}"
        )

    rotation_verified = None
    rotation_path = os.path.join(converted_dir, "optional", "quarot.safetensors")
    if os.path.isfile(rotation_path) and conv_leaf_head:
        try:
            with safe_open(rotation_path, framework="pt", device="cpu") as handle:
                if "global_rotation" not in handle.keys():
                    rotation = None
                else:
                    rotation = handle.get_tensor("global_rotation").float()
        except Exception as exc:  # pragma: no cover - diagnostic only
            print(f"  could not read {rotation_path}: {exc}")
            rotation = None
        if rotation is not None:
            if tuple(rotation.shape) == (32, 32) and width % 32 == 0:
                rotation = torch.block_diag(*([rotation] * (width // 32)))
            if tuple(rotation.shape) == (width, width):
                n = min(256, rows_total)
                ho = _read_rows(
                    original_dir, wm_orig, args.head_key, 0, n
                )
                hc = _read_rows(
                    converted_dir, wm_conv, args.head_key, 0, n
                )
                folded = ho * g.float().unsqueeze(0)
                rel_r = float(
                    (folded @ rotation - hc).norm()
                    / hc.norm().clamp_min(1e-30)
                )
                rel_rt = float(
                    (folded @ rotation.T - hc).norm()
                    / hc.norm().clamp_min(1e-30)
                )
                rotation_verified = min(rel_r, rel_rt) < 0.02
                print(
                    f"  QuaRot rotation check ({n} sampled rows): "
                    f"rel_err(head_conv vs (head_orig*norm)@R)={rel_r:.4g}, "
                    f"with R^T={rel_rt:.4g} verified={rotation_verified}"
                )
            else:
                print(
                    f"  optional/quarot global_rotation has unexpected shape "
                    f"{tuple(rotation.shape)}"
                )
    else:
        print(
            f"  {rotation_path} not found (or no draft head leaf); "
            "rotation check skipped"
        )

    # ---- 4. draft final norm -----------------------------------------
    print(f"\n[4] draft final RMSNorm ({args.draft_norm_key})")
    dn_orig = _load_tensor(original_dir, wm_orig, args.draft_norm_key)
    dn_conv = _load_tensor(converted_dir, wm_conv, args.draft_norm_key)
    print("  " + _describe("original", dn_orig))
    print("  " + _describe("converted", dn_conv))
    if dn_orig.shape != dn_conv.shape:
        raise SystemExit(
            f"draft norm shape mismatch: {tuple(dn_orig.shape)} vs "
            f"{tuple(dn_conv.shape)}"
        )
    do = dn_orig.double().reshape(-1)
    dc = dn_conv.double().reshape(-1)
    draft_norm_max_diff = float((dc - do).abs().max())

    # ---- 5. markov head ----------------------------------------------
    print("\n[5] markov head")
    embed_orig = _load_tensor(original_dir, wm_orig, args.markov_embed_key)
    embed_conv = _load_tensor(converted_dir, wm_conv, args.markov_embed_key)
    head_orig = _load_tensor(original_dir, wm_orig, args.markov_head_key)
    head_conv = _load_tensor(converted_dir, wm_conv, args.markov_head_key)
    print(
        f"  embed dtype original/converted: "
        f"{embed_orig.dtype}/{embed_conv.dtype}; "
        f"head dtype: {head_orig.dtype}/{head_conv.dtype}"
    )
    markov_embed_diff = (
        float((embed_orig.double() - embed_conv.double()).abs().max())
        if embed_orig.shape == embed_conv.shape
        else float("nan")
    )
    markov_head_diff = (
        float((head_orig.double() - head_conv.double()).abs().max())
        if head_orig.shape == head_conv.shape
        else float("nan")
    )
    print(
        f"  max |converted - original|: embed={markov_embed_diff:.4g} "
        f"head={markov_head_diff:.4g}"
    )
    sigma_markov_orig = _markov_sigma(embed_orig, head_orig)
    sigma_markov_conv = _markov_sigma(embed_conv, head_conv)

    # ---- 6. predicted draft logits scale ------------------------------
    # Assumes draft hidden rows have RMS ~1 before the draft final norm, which
    # cancels in the ratio between checkpoints.
    sigma_base_orig = math.sqrt(
        float(((do * do) * energy_orig).sum()) / max(rows_total, 1)
    )
    sigma_base_conv = math.sqrt(
        float(((dc * dc) * energy_conv).sum()) / max(rows_total, 1)
    )
    # Exact per-column compensation: draft_norm /= g (the fold factor).
    safe_g = g.clamp_min(1e-30)
    fixed = dc / safe_g
    sigma_base_fixed = math.sqrt(
        float(((fixed * fixed) * energy_conv).sum()) / max(rows_total, 1)
    )
    fixed_scalar = dc / max(global_scale, 1e-30)
    sigma_base_fixed_scalar = math.sqrt(
        float(((fixed_scalar * fixed_scalar) * energy_conv).sum())
        / max(rows_total, 1)
    )
    scalar_factor = (
        sigma_base_orig / sigma_base_conv if sigma_base_conv > 0 else float("nan")
    )

    print("\n[6] predicted draft base-logit vs markov-bias RMS")
    print(
        "  (base logits = shared lm_head @ draft_norm(h); unit-RMS draft hidden)"
    )
    print(
        f"  base-logit RMS : original={sigma_base_orig:.6g} "
        f"converted={sigma_base_conv:.6g} "
        f"ratio={sigma_base_conv / max(sigma_base_orig, 1e-30):.6g}"
    )
    print(
        f"  markov-bias RMS: original={sigma_markov_orig:.6g} "
        f"converted={sigma_markov_conv:.6g}"
    )
    print(
        f"  base/markov ratio: original="
        f"{sigma_base_orig / max(sigma_markov_orig, 1e-30):.4g} "
        f"converted="
        f"{sigma_base_conv / max(sigma_markov_conv, 1e-30):.4g}"
    )

    # ---- 7. verdict ---------------------------------------------------
    column_folded = corr > 0.99 and rel_fold_residual < 0.05
    scalar_folded = rel_global_residual < 0.05
    conv_norm_is_one = ones_deviation < 1e-6
    draft_norm_unchanged = draft_norm_max_diff < 1e-7
    shrunk = sigma_base_conv < 0.9 * sigma_base_orig
    confirmed = (
        (column_folded or scalar_folded)
        and conv_norm_is_one
        and draft_norm_unchanged
        and shrunk
    )

    print("\n[7] verdict")
    print(f"  per-column fold relation holds: {column_folded}")
    print(f"  global-scalar fold relation holds: {scalar_folded}")
    print(f"  converted target final norm is all ones: {conv_norm_is_one}")
    print(f"  draft mtp.2.norm.weight unchanged: {draft_norm_unchanged}")
    print(f"  draft base logits shrank: {shrunk}")
    print(f"  QuaRot rotation relation holds: {rotation_verified}")
    print(f"  draft head leaf matches original head: {draft_leaf_head_matches}")
    print(f"  draft embed leaf matches original embed: {draft_leaf_embed_matches}")
    quarot_explained = (
        conv_norm_is_one
        and draft_norm_unchanged
        and draft_leaf_head_matches
        and draft_leaf_embed_matches
        and rotation_verified is not False
    )
    if confirmed:
        print(
            "  CONFIRMED: the w4a8 conversion folded the target final RMSNorm "
            "into lm_head, left the draft's own final norm untouched, so the "
            "shared head shrinks draft base logits while the Markov bias "
            "stays unchanged."
        )
        if column_folded:
            print(
                "  Exact fix: set draft mtp.2.norm.weight = "
                "draft_norm / original_target_norm.weight (per column). "
                f"Scalar approximation: multiply by {scalar_factor:.4g}."
            )
            predicted_fixed = sigma_base_fixed
        else:
            print(
                "  Scalar fix: multiply draft mtp.2.norm.weight by "
                f"{1.0 / max(global_scale, 1e-30):.6g}."
            )
            predicted_fixed = sigma_base_fixed_scalar
        print(
            f"  Predicted base-logit RMS after the fix: "
            f"{predicted_fixed:.6g} (original: {sigma_base_orig:.6g})."
        )
    elif quarot_explained:
        print(
            "  EXPLAINED BY QUAROT EXPORT: the converted target head is the "
            "original head * final-norm weight, right-multiplied by the QuaRot "
            "rotation, which mixes columns (hence the failed per-column fit). "
            "The draft blocks and their final norm stay in the original basis, "
            "and the export carries unrotated draft leaves "
            f"({conv_leaf_embed[0] if conv_leaf_embed else '?'} / "
            f"{conv_leaf_head[-1] if conv_leaf_head else '?'}). Before the "
            "DSpark draft-leaf fix, SpecForge fed the draft the rotated/folded "
            "target embed.weight and head.weight, so draft base logits were in "
            "the wrong basis; they were not merely scaled. The teacher path is "
            "unaffected because target_last_hidden_states are in the rotated "
            "basis and pair with the target head."
        )
        print(
            "  SpecForge now uses the draft leaves for draft embeddings/base "
            "logits (mtp.0.embed.weight and mtp.<last>.head.weight) and keeps "
            "target head.weight for the teacher distribution; do not rescale "
            "mtp.2.norm.weight."
        )
    else:
        print(
            "  NOT CONFIRMED: at least one check failed; see the numbers above. "
            "The straightforward fold-into-lm_head story does not fully explain "
            "this pair of checkpoints."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
