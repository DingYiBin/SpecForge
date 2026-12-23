#!/usr/bin/env python3
"""Inspect one windowed DSpark run's spill files before blaming the loss.

The trainer reads the vLLM-xyserve capture features straight from
``{spill_root}/{run_id}/*.ckpt``.  When the logged DSpark loss looks like
``ce_loss ~ ln(vocab)`` and ``l1_loss ~ 2.0`` (draft and target distributions
disjoint), the cheapest way to split the problem is:

1. are the tensors present, finite and in the expected shape/dtype?
2. do the 32 child windows really line up (overlap/stride, loss_mask)?
3. is the *teacher* side healthy: does ``lm_head(target_last_hidden_states)``
   actually predict the next token (shift 1), or a different shift?

This script answers those three questions without loading the draft model.

Run it on the training node, in the SpecForge environment:

    python tools/scripts/inspect_dsv41_spill.py \
        --spill-dir /tmp/specforge-spill/<run_id> \
        --model-path /path/to/DeepSeek-V4.1-Flash-1214 \
        --max-files 4

``<run_id>`` is the value printed as ``run id`` by the smoke launcher, and
``/tmp/specforge-spill`` is the launcher's default ``SPILL_ROOT``.  These are
NOT the training output directory: ``{output_dir}/{run_id}-latest/`` only holds
``training_state*.pt``.  Children are removed after each optimizer-boundary
durable ack and again at the end of the producer attempt; a successful run
normally leaves an empty directory, so this script is useful only when files
remain from a failed or interrupted run.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

_CHILD_RE = re.compile(r"^(?P<parent>.*)__w(?P<window>\d+)$")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spill-dir",
        required=True,
        help="directory holding <run_id>/ or the .ckpt files themselves",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="target checkpoint for the lm_head teacher check (optional)",
    )
    parser.add_argument("--lm-head-key", default="head.weight")
    parser.add_argument("--max-files", type=int, default=4)
    parser.add_argument(
        "--sample-tokens",
        type=int,
        default=64,
        help="how many positions to score in the teacher check",
    )
    parser.add_argument("--overlap", type=int, default=128)
    return parser.parse_args()


def _load(path: str):
    import torch

    try:
        return torch.load(path, map_location="cpu", mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _iter_ckpts(spill_dir: str):
    if os.path.isfile(spill_dir):
        return [spill_dir]
    run_dirs = [
        os.path.join(spill_dir, name)
        for name in os.listdir(spill_dir)
        if os.path.isdir(os.path.join(spill_dir, name))
    ]
    files = sorted(glob.glob(os.path.join(spill_dir, "*.ckpt")))
    if not files:
        for run_dir in sorted(run_dirs):
            files.extend(sorted(glob.glob(os.path.join(run_dir, "*.ckpt"))))
    return files


def _window_info(path: str):
    stem = os.path.basename(path)[: -len(".ckpt")]
    match = _CHILD_RE.match(stem)
    if match is None:
        return stem, -1
    return match.group("parent"), int(match.group("window"))


def _stats(name: str, tensor) -> str:
    import torch

    if tensor.is_floating_point():
        x = tensor.float()
        finite = torch.isfinite(x)
        n_nan = int(torch.isnan(x).sum())
        n_inf = int((~finite).sum()) - n_nan
        zeros = int((x == 0).sum())
        numel = x.numel()
        finite_x = x[finite]
        if finite_x.numel():
            mean = float(finite_x.mean())
            std = float(finite_x.std(unbiased=False))
            vmin = float(finite_x.min())
            vmax = float(finite_x.max())
        else:
            mean = std = vmin = vmax = float("nan")
        return (
            f"{name}: {tuple(tensor.shape)} {tensor.dtype} "
            f"zeros={zeros / max(numel, 1):.3f} nan={n_nan} inf={n_inf} "
            f"mean={mean:.4g} std={std:.4g} min={vmin:.4g} max={vmax:.4g}"
        )
    if tensor.dtype == torch.bool:
        return f"{name}: {tuple(tensor.shape)} {tensor.dtype} true={int(tensor.sum())}"
    return (
        f"{name}: {tuple(tensor.shape)} {tensor.dtype} "
        f"min={int(tensor.min()) if tensor.numel() else 0} "
        f"max={int(tensor.max()) if tensor.numel() else 0}"
    )


def _find_weight_file(model_path: str, key: str):
    for index_path in glob.glob(os.path.join(model_path, "*.index.json")):
        with open(index_path, encoding="utf-8") as stream:
            weight_map = json.load(stream).get("weight_map", {})
        if key in weight_map:
            return os.path.join(model_path, weight_map[key])
    for path in glob.glob(os.path.join(model_path, "*.safetensors")):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as handle:
            if key in handle.keys():
                return path
    return None


def _aux_consistency(tensors) -> None:
    """Check that the draft input feature (aux) looks like the teacher's stream."""
    import torch

    if "hidden_states" not in tensors or "target_last_hidden_states" not in tensors:
        return
    aux = tensors["hidden_states"]
    target = tensors["target_last_hidden_states"]
    if aux.ndim < 3 or target.ndim < 3:
        return
    aux = aux[0].float()
    target = target[0].float()
    width = aux.shape[-1]
    target_width = target.shape[-1]
    if width % target_width != 0:
        print(f"  aux width {width} is not a multiple of target {target_width}")
        return
    layers = width // target_width
    if aux.shape[0] != target.shape[0]:
        print(
            f"  aux/target length mismatch: {aux.shape[0]} != {target.shape[0]}"
        )
        return
    slices = aux.view(aux.shape[0], layers, target_width)
    print(f"  aux slices ({layers} x {target_width}):")
    for index in range(layers):
        chunk = slices[:, index]
        print(
            f"    layer_slice[{index}]: std={float(chunk.std(unbiased=False)):.4g} "
            f"absmax={float(chunk.abs().max()):.4g} "
            f"absmean={float(chunk.abs().mean()):.4g}"
        )
    target_norm = target.norm(dim=-1).clamp_min(1e-6)
    for index in range(layers):
        chunk = slices[:, index]
        cos = ((chunk * target).sum(dim=-1) / (chunk.norm(dim=-1).clamp_min(1e-6) * target_norm))
        maxdiff = (chunk - target).abs().max()
        if float(maxdiff) == 0.0:
            print(f"    layer_slice[{index}] == target_last_hidden_states (DUPLICATED)")
        print(
            f"    cos(layer_slice[{index}], target_last_hidden_states)="
            f"{float(cos.mean()):.3f} max_abs_diff={float(maxdiff):.4g}"
        )
    for i in range(layers):
        for j in range(i + 1, layers):
            a = slices[:, i].flatten()
            b = slices[:, j].flatten()
            cos = (a @ b) / (a.norm() * b.norm()).clamp_min(1e-6)
            same = bool(torch.equal(slices[:, i], slices[:, j]))
            print(
                f"    slice[{i}] vs slice[{j}]: cos={float(cos):.4f} "
                f"identical={same}"
            )


def _markov_probe(
    tensors, model_path: str, max_tokens: int, stage: int = 2
) -> None:
    """Score the markov-head bigram bias alone on the same tokens.

    Compares the CE the draft's previous-token logit bias can explain vs the
    logged draft CE. If markov-only CE is already close to the logged draft CE,
    the 3-stage draft transformer contributes almost nothing and the aux
    features (or the draft forward) are broken.
    """
    import torch

    from safetensors import safe_open

    if "input_ids" not in tensors:
        return
    candidates = [
        (f"mtp.{stage}.markov_head.embed.weight", f"mtp.{stage}.markov_head.head.weight"),
        (f"mtp.{stage}.markov_head.markov_w1.weight", f"mtp.{stage}.markov_head.markov_w2.weight"),
    ]
    pair = next(
        (
            keys
            for keys in candidates
            if _find_weight_file(model_path, keys[1]) is not None
            and _find_weight_file(model_path, keys[0]) is not None
        ),
        None,
    )
    if pair is None:
        print("  markov probe skipped: markov_head embed/head not found")
        return
    w1_file = _find_weight_file(model_path, pair[0])
    w2_file = _find_weight_file(model_path, pair[1])
    with safe_open(w1_file, framework="pt") as handle:
        w1 = handle.get_tensor(pair[0]).float()
    with safe_open(w2_file, framework="pt") as handle:
        w2 = handle.get_tensor(pair[1]).float()
    if w1.ndim != 2 or w2.ndim != 2 or w1.shape[1] != w2.shape[1]:
        print(
            "  markov probe skipped: unexpected markov shapes "
            f"{tuple(w1.shape)} / {tuple(w2.shape)}"
        )
        return

    input_ids = tensors["input_ids"][0]
    mask = tensors.get("loss_mask")
    seq_len = int(input_ids.shape[0])
    positions = [
        i
        for i in range(1, seq_len - 1)
        if (mask is None or int(mask.reshape(-1)[i]) > 0)
        and 0 <= int(input_ids[i]) < w1.shape[0]
        and 0 <= int(input_ids[i + 1]) < w1.shape[0]
    ]
    if not positions:
        return
    step = max(1, len(positions) // max(max_tokens, 1))
    positions = positions[::step][:max_tokens]
    prev = input_ids[torch.tensor(positions, dtype=torch.long)]
    nxt = input_ids[torch.tensor(positions, dtype=torch.long) + 1]
    logits = w1.index_select(0, prev) @ w2.t()
    log_probs = torch.log_softmax(logits, dim=-1)
    ce = -log_probs.gather(1, nxt.unsqueeze(-1)).squeeze(-1)
    top1 = (logits.argmax(dim=-1) == nxt).float()
    print(
        f"  markov-only bigram ({len(positions)} positions): "
        f"ce={float(ce.mean()):.3f} top1={float(top1.mean()):.3f}"
    )


def _teacher_check(
    path: str, tensors, model_path: str, lm_head_key: str, max_tokens: int
) -> None:
    import torch

    from safetensors import safe_open

    if "target_last_hidden_states" not in tensors:
        print("  teacher check skipped: no target_last_hidden_states feature")
        return
    if "input_ids" not in tensors:
        print("  teacher check skipped: no input_ids feature")
        return
    weight_file = _find_weight_file(model_path, lm_head_key)
    if weight_file is None:
        print(f"  teacher check skipped: {lm_head_key} not found under {model_path}")
        return
    with safe_open(weight_file, framework="pt") as handle:
        head = handle.get_tensor(lm_head_key).float()

    hidden = tensors["target_last_hidden_states"]
    input_ids = tensors["input_ids"]
    if hidden.ndim < 2 or input_ids.ndim < 2 or hidden.shape[0] != input_ids.shape[0]:
        print("  teacher check skipped: unexpected feature ranks")
        return
    if hidden.shape[-1] != head.shape[1]:
        print(
            "  teacher check skipped: target hidden width "
            f"{hidden.shape[-1]} != lm_head input width {head.shape[1]}"
        )
        return
    seq_len = input_ids.shape[1]
    mask = tensors.get("loss_mask")
    candidates = [
        i
        for i in range(1, seq_len - 2)
        if (mask is None or int(mask.reshape(-1)[i]) > 0)
        and 0 <= int(input_ids[0, i + 1]) < head.shape[0]
    ]
    if not candidates:
        print("  teacher check skipped: no valid positions")
        return
    step = max(1, len(candidates) // max(max_tokens, 1))
    positions = candidates[::step][:max_tokens]
    idx = torch.tensor(positions, dtype=torch.long)
    h = hidden[0].index_select(0, idx).float()
    logits = h @ head.t()
    log_probs = torch.log_softmax(logits, dim=-1)
    top1 = logits.argmax(dim=-1)
    probs = torch.softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    print(
        f"  teacher ({len(positions)} positions): "
        f"top1_prob_mean={float(probs.max(dim=-1).values.mean()):.3f} "
        f"entropy_mean={float(entropy.mean()):.3f}"
    )
    for shift in (0, 1, 2):
        target = input_ids[0].index_select(0, idx + shift)
        safe = target.clamp(0, logits.shape[-1] - 1)
        chosen = log_probs.gather(1, safe.unsqueeze(-1)).squeeze(-1)
        print(
            f"  teacher CE(hidden[i] -> token[i+{shift}]): "
            f"ce={float(-chosen.mean()):.3f} "
            f"top1={float((top1 == target).float().mean()):.3f}"
        )


def main() -> int:
    args = _parse_args()
    files = _iter_ckpts(args.spill_dir)
    if not files:
        print(f"no windowed spill .ckpt files under {args.spill_dir}", file=sys.stderr)
        print(
            "hint: spill children live under {spill_root}/{run_id} (default "
            "spill_root=/tmp/specforge-spill), NOT in the training output "
            "directory. A finished run usually leaves none: consumers delete "
            "each child at its optimizer-boundary ack and the producer deletes "
            "every published child when the attempt ends; only failed or "
            "interrupted runs can leave files under "
            "/tmp/specforge-spill/<run_id>.",
            file=sys.stderr,
        )
        return 1
    print(f"found {len(files)} spill file(s) under {args.spill_dir}")

    inspected = 0
    loaded: dict[str, object] = {}
    for path in files:
        if inspected >= args.max_files:
            break
        tensors = _load(path)
        if not isinstance(tensors, dict):
            print(f"{os.path.basename(path)}: unexpected payload {type(tensors)}")
            continue
        parent, window = _window_info(path)
        loaded[path] = tensors
        print(f"\n== {os.path.basename(path)} (window={window}) ==")
        for name in sorted(tensors):
            print("  " + _stats(name, tensors[name]))
        if "hidden_states" in tensors and "target_last_hidden_states" in tensors:
            width = tensors["hidden_states"].shape[-1]
            target_width = tensors["target_last_hidden_states"].shape[-1]
            print(
                f"  aux width={width} target width={target_width} "
                f"(expect aux = 3*target = {3 * target_width})"
            )
            if width != 3 * target_width:
                print("  !! aux feature is not a 3-layer concat of target width")
            _aux_consistency(tensors)
        inspected += 1

    # Overlap / stride consistency inside each parent group.
    groups: dict[str, list[tuple[int, str]]] = {}
    for path in files:
        parent, window = _window_info(path)
        if window >= 0:
            groups.setdefault(parent, []).append((window, path))
    print("\n== window geometry ==")
    for parent, items in sorted(groups.items())[:2]:
        items.sort()
        print(f"  parent {parent}: {len(items)} children")
        for (w0, p0), (w1, p1) in zip(items, items[1:]):
            t0 = _load(p0) if p0 not in loaded else loaded[p0]
            t1 = _load(p1) if p1 not in loaded else loaded[p1]
            names = set(t0) & set(t1)
            for name in ("input_ids", "loss_mask", "hidden_states", "target_last_hidden_states"):
                if name not in names:
                    continue
                a = t0[name]
                b = t1[name]
                if a.ndim < 2 or b.ndim < 2:
                    continue
                left = a[:, -args.overlap :]
                right = b[:, : args.overlap]
                if left.shape != right.shape:
                    print(f"  !! {name} overlap shape {tuple(left.shape)} != {tuple(right.shape)}")
                    continue
                same = bool((left == right).all()) if name != "loss_mask" else True
                print(
                    f"  w{w0}->w{w1} {name}: overlap_equal={same}"
                    if name != "loss_mask"
                    else f"  w{w0}->w{w1} {name}: "
                    f"w{w1} head zeros={int((right == 0).sum())}/{right.numel()}"
                )

    if args.model_path:
        print("\n== teacher (lm_head) check ==")
        for path, tensors in list(loaded.items())[:2]:
            print(f"-- {os.path.basename(path)}")
            _teacher_check(
                path, tensors, args.model_path, args.lm_head_key, args.sample_tokens
            )
            _markov_probe(tensors, args.model_path, args.sample_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
