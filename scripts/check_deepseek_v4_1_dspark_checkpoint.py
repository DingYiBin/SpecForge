#!/usr/bin/env python3
"""Verify a DeepSeek-V4.1 DSpark draft config against a target checkpoint.

This is a weight-free structural check: it builds the draft model on the
``meta`` device, validates the draft config against the target's text config,
and compares every expected ``mtp.*`` key with the target's safetensors index
(including DeepSeek-V4.1's ``markov_head.embed``/``head`` spelling and expert
grouping). Run it before a long offline capture/training job.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
from specforge.modeling.draft.deepseek_v4_dspark import (
    build_ckpt_to_model_key_map,
    resolve_dspark_target_attn_input,
)
from specforge.modeling.target.offline_config import load_offline_target_config

INDEX_FILE = "model.safetensors.index.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument(
        "--draft-config",
        default="configs/deepseek-v4.1-flash-dspark.json",
        type=Path,
    )
    parser.add_argument("--group-size", type=int, default=None)
    return parser.parse_args()


def _config_mismatches(draft, target_text) -> list[str]:
    method = dict(getattr(draft, "dflash_config", None) or {})
    checks = {
        "hidden_size": (draft.hidden_size, target_text.hidden_size),
        "vocab_size": (draft.vocab_size, target_text.vocab_size),
        "moe_intermediate_size": (
            draft.moe_intermediate_size,
            target_text.moe_intermediate_size,
        ),
        "q_lora_rank": (draft.q_lora_rank, target_text.q_lora_rank),
        "head_dim": (draft.head_dim, target_text.head_dim),
        "num_attention_heads": (
            draft.num_attention_heads,
            target_text.num_attention_heads,
        ),
        "rms_norm_eps": (draft.rms_norm_eps, target_text.rms_norm_eps),
        "hc_mult": (draft.hc_mult, target_text.hc_mult),
        "hc_eps": (draft.hc_eps, target_text.hc_eps),
        "hc_sinkhorn_iters": (
            draft.hc_sinkhorn_iters,
            target_text.hc_sinkhorn_iters,
        ),
        "sliding_window": (draft.sliding_window, target_text.sliding_window),
        "dspark_n_routed_experts": (
            getattr(draft, "dspark_n_routed_experts", None),
            getattr(target_text, "dspark_n_routed_experts", None),
        ),
        "dspark_num_experts_per_tok": (
            getattr(draft, "dspark_num_experts_per_tok", None),
            getattr(target_text, "dspark_num_experts_per_tok", None),
        ),
        "dflash_config.target_layer_ids": (
            list(method.get("target_layer_ids") or []),
            list(getattr(target_text, "dspark_target_layer_ids", ()) or ()),
        ),
        "dflash_config.num_layers": (
            method.get("num_layers"),
            getattr(target_text, "num_nextn_predict_layers", None),
        ),
        "dflash_config.block_size": (
            method.get("block_size"),
            getattr(target_text, "dspark_block_size", None),
        ),
        "dflash_config.markov_rank": (
            method.get("markov_rank"),
            getattr(target_text, "dspark_markov_rank", None),
        ),
        "dflash_config.mask_token_id": (
            method.get("mask_token_id"),
            getattr(target_text, "dspark_noise_token_id", None),
        ),
    }
    return [
        f"{name}: draft={actual!r} target={expected!r}"
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]


def main() -> int:
    args = parse_args()
    model_path = args.model_path.expanduser().resolve()
    index_path = model_path / INDEX_FILE
    if not index_path.is_file():
        raise FileNotFoundError(f"missing {INDEX_FILE}: {model_path}")
    with index_path.open(encoding="utf-8") as stream:
        weight_map = json.load(stream).get("weight_map", {})
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path} has no weight_map")

    draft_config = AutoDraftModelConfig.from_file(str(args.draft_config))
    target_config = load_offline_target_config(model_path)
    target_text = getattr(target_config, "text_config", target_config)
    errors = _config_mismatches(draft_config, target_text)
    if getattr(target_text, "model_type", None) not in (
        "deepseek_v41_text",
        "deepseek_v41",
    ) and getattr(target_config, "model_type", None) not in (
        "deepseek_v41",
        "deepseek_v41_text",
    ):
        errors.append(
            "target is not DeepSeek-V4.1: "
            f"model_type={getattr(target_config, 'model_type', None)!r}"
        )
    if getattr(draft_config, "q_head_norm", True) is not False:
        errors.append("V4.1 draft must set q_head_norm=false")
    if not getattr(draft_config, "hc_pre_from_prev_sublayer", False):
        errors.append("V4.1 draft must set hc_pre_from_prev_sublayer=true")
    if not resolve_dspark_target_attn_input(draft_config):
        errors.append("V4.1 draft must capture target attention inputs")

    with torch.device("meta"):
        model = AutoDraftModel.from_config(draft_config)
    model_keys = {
        key for key in model.state_dict() if key.startswith("mtp.")
    }
    checkpoint_keys = set(weight_map)
    group_size = args.group_size or int(
        getattr(draft_config, "moe_train_group_size", 32)
    )
    key_map = build_ckpt_to_model_key_map(
        model_keys, checkpoint_keys, group_size
    )
    missing = sorted(model_keys - set(key_map))
    extra = sorted(
        {
            key
            for key in checkpoint_keys
            if key.startswith("mtp.")
        }
        - set(key_map.values())
    )

    print(f"target: {model_path}")
    print(f"draft config: {args.draft_config}")
    print(
        f"model mtp keys: {len(model_keys)}, mapped: {len(key_map)}, "
        f"missing: {len(missing)}"
    )
    print(f"checkpoint mtp keys ignored (scales/extra): {len(extra)}")
    if errors:
        print("config mismatches:")
        for error in errors:
            print(f"  - {error}")
    if missing:
        print("missing model keys:")
        for key in missing[:40]:
            print(f"  - {key}")
        if len(missing) > 40:
            print(f"  ... ({len(missing)} total)")
    ignored_non_scale = [key for key in extra if not key.endswith(".scale")]
    if ignored_non_scale:
        print("ignored non-scale checkpoint keys:")
        for key in ignored_non_scale[:20]:
            print(f"  - {key}")
    if errors or missing:
        return 1
    print("OK: draft config and checkpoint mtp/* keys are consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
