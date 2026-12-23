# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Algorithm-owned model and configuration providers.

The public assembler owns topology and lifecycle.  This module owns the facts
that vary by draft method: how to create its config and model, which target
features it captures, and which dataset policies it needs.  All heavy imports
remain inside callables so resolving the algorithm registry stays import-light.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from specforge.config import Config
    from specforge.modeling.draft.dflash_kernels import DFlashKernels


@dataclass
class AlgorithmModelParts:
    """Algorithm-specific pieces returned to the application assembler."""

    model: Any
    target_head: Any = None
    capture_layers: Optional[List[int]] = None


def dflash_needs_input_tools(cfg: Config, draft_model: Any) -> bool:
    method_config = getattr(draft_model.config, "dflash_config", None) or {}
    needs_mask_fallback = (
        cfg.model.mask_token_id is None and method_config.get("mask_token_id") is None
    )
    return cfg.mode == "online" or needs_mask_fallback


def _torch_dtype(cfg: Config):
    import torch

    return getattr(torch, cfg.model.torch_dtype)


def _device():
    from specforge.utils import get_local_device

    return get_local_device()


def _flag(name: str) -> bool:
    """Read a boolean environment variable; false when absent or '0'/'false'."""
    val = os.environ.get(name)
    return val is not None and val.lower() not in ("0", "false", "no", "off")


def _warm_start(
    cfg: Config,
    draft_model: Any,
    draft_config: Any,
    *,
    allow_missing_embedding: bool = False,
) -> None:
    if not cfg.model.draft_checkpoint_path:
        return

    # FSDP FULL_SHARD broadcasts module states from rank 0 during wrapping
    # (sync_module_states=True).  When the HCCL backend correctly supports
    # large-tensor broadcast we can load on rank 0 only and skip 8× disk
    # I/O + CPU dequantization.  Opt-in via SPECFORGE_RANK0_WARMSTART=1.
    if _flag("SPECFORGE_RANK0_WARMSTART"):
        import torch.distributed as dist

        if dist.is_initialized() and dist.get_rank() != 0:
            return
    from specforge.training.model_loading import warm_start_draft_model

    report = warm_start_draft_model(
        draft_model,
        cfg.model.draft_checkpoint_path,
        draft_config=draft_config,
        strategy=cfg.training.strategy,
        allow_missing_embedding=allow_missing_embedding,
        cache_dir=cfg.model.cache_dir,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    # The loader logs at INFO level, but SpecForge does not configure the root
    # logger, so the "Warm-started N ... tensors" line is otherwise invisible
    # (root level defaults to WARNING). Opt in with SPECFORGE_VERIFY_WARMSTART=1
    # to prove which checkpoint/path was actually loaded for each rank.
    if _flag("SPECFORGE_VERIFY_WARMSTART"):
        print(
            "[warmstart] "
            f"source={report.source} format={report.checkpoint_format} "
            f"loaded={report.loaded_keys} missing={len(report.missing_keys)} "
            f"embedding={report.loaded_embedding}",
            flush=True,
        )


def _load_vocab_mapping(cfg: Config, draft_model: Any) -> None:
    if cfg.model.vocab_mapping_path:
        draft_model.load_vocab_mapping(cfg.model.vocab_mapping_path)


def build_eagle3_draft(cfg: Config, draft_config: PretrainedConfig):
    from specforge.modeling.auto import AutoDraftModel

    draft_model = AutoDraftModel.from_config(
        draft_config,
        attention_backend=cfg.training.attention_backend,
        torch_dtype=_torch_dtype(cfg),
    )
    _warm_start(
        cfg,
        draft_model,
        draft_config,
        allow_missing_embedding=True,
    )
    _load_vocab_mapping(cfg, draft_model)
    if cfg.model.load_target_embedding:
        draft_model.load_embedding(
            cfg.model.target_model_path,
            embedding_key=cfg.model.embedding_key,
        )
    draft_model.freeze_embedding()
    return draft_model.to(device=_device(), dtype=_torch_dtype(cfg))


def build_peagle_draft(cfg: Config, draft_config: PretrainedConfig):
    from specforge.modeling.draft.peagle import PEagleDraftModel

    draft_model = PEagleDraftModel(
        draft_config,
        norm_before_residual=cfg.training.norm_before_residual,
    )
    if cfg.model.load_target_embedding:
        draft_model.load_embedding(
            cfg.model.target_model_path,
            embedding_key=cfg.model.embedding_key,
        )
    _warm_start(
        cfg,
        draft_model,
        draft_config,
        allow_missing_embedding=True,
    )
    _load_vocab_mapping(cfg, draft_model)
    return draft_model.to(device=_device(), dtype=_torch_dtype(cfg))


def peagle_resume_contract(
    _cfg: Config, draft_model: Any, model: Any
) -> Dict[str, Any]:
    """Persist the resolved P-EAGLE model and objective semantics."""

    return {
        "peagle_num_draft_layers": len(draft_model.layers),
        "peagle_norm_before_residual": bool(draft_model.norm_before_residual),
        "peagle_num_depths": int(model.num_depths),
        "peagle_down_sample_ratio": float(model.down_sample_ratio),
        "peagle_down_sample_ratio_min": float(model.down_sample_ratio_min),
        "peagle_mask_token_id": int(model.mask_token_id),
    }


def _maybe_dump_warmstart_weights(draft_model: Any) -> None:
    """Persist the post-warm-start draft weights for an offline value check.

    Disabled by default. ``SPECFORGE_DUMP_WARMSTART_WEIGHTS=<file>.pt`` writes
    the model's ``mtp.*`` state right after the warm start and the device/dtype
    move (before any optimizer step or FSDP wrap), with the same
    ``{"draft_state_dict": ...}`` shape as ``training_state.pt`` so
    ``tools/scripts/check_dsv41_warmstart_weights.py`` can diff it against the
    source checkpoint. Only rank 0 writes unless
    ``SPECFORGE_DUMP_WARMSTART_ALL_RANKS=1``. Optional
    ``SPECFORGE_DUMP_WARMSTART_MATCH=<substr>[,<substr>...]`` keeps only keys
    containing one of the substrings (for a small sample dump); the full model
    is tens of GiB.
    """
    path = os.environ.get("SPECFORGE_DUMP_WARMSTART_WEIGHTS")
    if not path:
        return
    import torch

    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        if rank != 0 and not _flag("SPECFORGE_DUMP_WARMSTART_ALL_RANKS"):
            return
    if rank != 0:
        root, extension = os.path.splitext(path)
        path = f"{root}_rank{rank}{extension}"
    match = [
        item
        for item in os.environ.get("SPECFORGE_DUMP_WARMSTART_MATCH", "").split(",")
        if item
    ]
    state = {
        name: value.detach().to("cpu")
        for name, value in draft_model.state_dict().items()
        if name.startswith("mtp.")
        and (not match or any(item in name for item in match))
    }
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save({"draft_state_dict": state}, tmp_path)
    os.replace(tmp_path, path)
    print(
        f"[warmstart-dump] wrote {len(state)} mtp tensors to {path} "
        f"({sum(t.numel() * t.element_size() for t in state.values()) / 1e9:.1f} GB)",
        flush=True,
    )


def _finish_registered_draft(
    cfg: Config,
    draft_config: PretrainedConfig,
    draft_model: Any,
):
    from specforge.modeling.auto import move_model_preserving_strict_fp32

    _warm_start(cfg, draft_model, draft_config)
    draft_model = move_model_preserving_strict_fp32(
        draft_model,
        device=_device(),
        dtype=_torch_dtype(cfg),
    )
    _maybe_dump_warmstart_weights(draft_model)
    return draft_model


def build_registered_draft(cfg: Config, draft_config: PretrainedConfig):
    from specforge.modeling.auto import AutoDraftModel
    from transformers import initialization as hf_init

    draft_config._attn_implementation = cfg.training.attention_backend
    if cfg.model.draft_checkpoint_path:
        with hf_init.no_init_weights():
            draft_model = AutoDraftModel.from_config(
                draft_config,
                torch_dtype=_torch_dtype(cfg),
            )
    else:
        draft_model = AutoDraftModel.from_config(
            draft_config,
            torch_dtype=_torch_dtype(cfg),
        )
    return _finish_registered_draft(cfg, draft_config, draft_model)


def build_dflash_draft(
    cfg: Config,
    draft_config: PretrainedConfig,
    kernels: Optional[DFlashKernels],
):
    from specforge.modeling.auto import AutoDraftModel

    draft_config._attn_implementation = cfg.training.attention_backend
    draft_model = AutoDraftModel.from_config(
        draft_config,
        torch_dtype=_torch_dtype(cfg),
        dflash_kernels=kernels,
    )
    return _finish_registered_draft(cfg, draft_config, draft_model)


def resolve_eagle_capture_layers(
    cfg: Config, draft_config: Any, target_config: Any
) -> List[int]:
    """Resolve EAGLE capture layers from run override, draft config, or target."""

    layers = cfg.model.aux_hidden_state_layer_ids
    if layers is None:
        eagle_config = (
            draft_config.get("eagle_config", {})
            if isinstance(draft_config, dict)
            else getattr(draft_config, "eagle_config", {})
        ) or {}
        layers = eagle_config.get("eagle_aux_hidden_state_layer_ids")
    if layers is None:
        target_config = getattr(target_config, "text_config", target_config)
        num_layers = int(target_config.num_hidden_layers)
        layers = [1, num_layers // 2 - 1, num_layers - 4]
    layers = list(layers)
    if len(layers) != 3 or any(not isinstance(i, int) or i < 0 for i in layers):
        raise ValueError(
            "resolved EAGLE capture layers must contain exactly three "
            f"non-negative integers, got {layers!r}"
        )
    return layers


def resolve_dflash_capture_layers(
    _cfg: Config, draft_config: Any, _target_config: Any
) -> List[int]:
    method_config = (
        draft_config.get("dflash_config", {})
        if isinstance(draft_config, dict)
        else getattr(draft_config, "dflash_config", {})
    ) or {}
    layers = list(method_config.get("target_layer_ids", []))
    if not layers:
        raise ValueError("draft config does not define target capture layer ids")
    return layers


def _resolve_mask_token_id(cfg: Config, draft_model: Any, tokenizer: Any) -> int:
    from specforge.training.model_utils import resolve_mask_token_id

    return resolve_mask_token_id(
        explicit=cfg.model.mask_token_id,
        tokenizer=tokenizer,
        draft_model=draft_model,
        embedding_vocab_size=int(draft_model.config.vocab_size),
    )


def build_eagle3_model(
    cfg: Config,
    draft_model: Any,
    draft_config: Any,
    target_config: Any,
    _tokenizer: Any,
) -> AlgorithmModelParts:
    from specforge.algorithms.eagle3.model import OnlineEagle3Model

    model = OnlineEagle3Model(
        draft_model=draft_model,
        length=cfg.training.ttt_length,
        attention_backend=cfg.training.attention_backend,
        lk_loss_type=cfg.training.lk_loss_type,
        kl_scale=cfg.training.kl_scale,
        kl_decay=cfg.training.kl_decay,
    ).to(device=_device(), dtype=_torch_dtype(cfg))
    needs_target_head = cfg.mode == "offline" or (
        cfg.deployment.mode == "disaggregated" and cfg.training.role == "consumer"
    )
    target_head = None
    if needs_target_head:
        from specforge.modeling.target.target_head import TargetHead

        target_head = TargetHead.from_pretrained(
            cfg.model.target_model_path,
            lm_head_key=cfg.model.lm_head_key,
            cache_dir=cfg.model.cache_dir,
            trust_remote_code=cfg.model.trust_remote_code,
        )
    return AlgorithmModelParts(
        model=model,
        target_head=target_head,
    )


def build_peagle_model(
    cfg: Config,
    draft_model: Any,
    _draft_config: Any,
    _target_config: Any,
    tokenizer: Any,
) -> AlgorithmModelParts:
    from specforge.algorithms.peagle.model import OnlinePEagleModel

    mask_token_id = _resolve_mask_token_id(cfg, draft_model, tokenizer)
    model = OnlinePEagleModel(
        draft_model=draft_model,
        mask_token_id=mask_token_id,
        num_depths=cfg.training.num_depths,
        down_sample_ratio=cfg.training.down_sample_ratio,
        down_sample_ratio_min=cfg.training.down_sample_ratio_min,
    ).to(device=_device(), dtype=_torch_dtype(cfg))
    # Server capture transports the final target hidden state instead of full
    # vocabulary logits.  The consumer resolves that representation through the
    # same frozen target head used by offline EAGLE3; no target model is loaded
    # in the trainer process.
    target_head = None
    if (
        cfg.mode == "online"
        and cfg.deployment.mode == "disaggregated"
        and cfg.training.role == "consumer"
    ):
        from specforge.modeling.target.target_head import TargetHead

        target_head = TargetHead.from_pretrained(
            cfg.model.target_model_path,
            lm_head_key=cfg.model.lm_head_key,
            cache_dir=cfg.model.cache_dir,
            trust_remote_code=cfg.model.trust_remote_code,
        )
    return AlgorithmModelParts(model=model, target_head=target_head)


def _draft_leaf_source(
    source: Any,
) -> Optional[tuple[str, str, str, dict]]:
    """Locate draft-owned pre-rotation embed/head keys in a QuaRot export.

    DeepSeek-V4.1 QuaRot exports rotate the backbone and fold its final norm
    into ``head.weight``, while the draft blocks stay in the original basis.
    The exporter therefore writes the draft's own unrotated copies under
    ``mtp.0.embed.weight`` and ``mtp.<last>.head.weight``.  Older checkpoints
    have no such keys and share the target leaves.

    Returns ``(model_dir, embed_key, head_key, weight_map)`` or None.
    """
    if not source:
        return None
    import glob
    import json
    import re

    path = os.path.abspath(os.path.expanduser(str(source)))
    if not os.path.isdir(path):
        return None
    for index_path in sorted(glob.glob(os.path.join(path, "*.index.json"))):
        try:
            with open(index_path, encoding="utf-8") as stream:
                weight_map = json.load(stream).get("weight_map", {})
        except (OSError, ValueError):
            continue
        if not isinstance(weight_map, dict):
            continue
        embed: List[tuple[int, str]] = []
        head: List[tuple[int, str]] = []
        for key in weight_map:
            match = re.fullmatch(r"mtp\.(\d+)\.embed\.weight", key)
            if match:
                embed.append((int(match.group(1)), key))
                continue
            match = re.fullmatch(r"mtp\.(\d+)\.head\.weight", key)
            if match:
                head.append((int(match.group(1)), key))
        if embed and head:
            embed.sort()
            head.sort()
            return path, embed[0][1], head[-1][1], weight_map
    return None


def _load_draft_leaf_parts(
    model_dir: str,
    weight_map: dict,
    embed_key: str,
    head_key: str,
    *,
    config: Any,
    device: str,
    dtype: Any,
    trust_remote_code: bool,
) -> Any:
    """Load QuaRot draft-owned embed/head into frozen modules.

    ``TargetEmbeddingsAndHead.from_pretrained`` resolves index files by glob
    order, which is ambiguous when a converted directory carries more than one
    index.  Here the shard comes from the same weight_map that located the
    draft leaves, so the tensor opened is the one that was checked.
    """
    import torch
    from safetensors import safe_open

    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

    if config is None:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_dir, trust_remote_code=trust_remote_code
        )
    parts = TargetEmbeddingsAndHead(config)
    for key, target in (
        (embed_key, parts.embed_tokens.weight),
        (head_key, parts.lm_head.weight),
    ):
        with safe_open(
            os.path.join(model_dir, weight_map[key]),
            framework="pt",
            device="cpu",
        ) as handle:
            value = handle.get_tensor(key)
        if tuple(value.shape) != tuple(target.shape):
            raise ValueError(
                f"draft leaf {key} shape {tuple(value.shape)} does not match "
                f"target shape {tuple(target.shape)}"
            )
        if not value.is_floating_point():
            raise ValueError(
                f"draft leaf {key} has non-floating dtype {value.dtype}; "
                "quantized draft leaves are not supported"
            )
        with torch.no_grad():
            target.copy_(value.to(target.dtype))
    parts.to(device=device, dtype=dtype)
    parts.eval()
    parts.requires_grad_(False)
    return parts


def _build_dflash_family_model(
    cfg: Config,
    draft_model: Any,
    tokenizer: Any,
    model_factory: Callable[[Dict[str, Any]], Any],
    *,
    target_config=None,
) -> AlgorithmModelParts:
    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

    mask_token_id = _resolve_mask_token_id(cfg, draft_model, tokenizer)
    draft_model.mask_token_id = mask_token_id
    method_config = getattr(draft_model.config, "dflash_config", None)
    if method_config is None:
        draft_model.config.dflash_config = {}
        method_config = draft_model.config.dflash_config
    method_config["mask_token_id"] = mask_token_id
    method_config["target_layer_ids"] = list(draft_model.target_layer_ids)

    target_parts = TargetEmbeddingsAndHead.from_pretrained(
        cfg.model.target_model_path,
        embed_key=cfg.model.embedding_key,
        lm_head_key=cfg.model.lm_head_key,
        cache_dir=cfg.model.cache_dir,
        device=_device().type,
        dtype=_torch_dtype(cfg),
        trust_remote_code=cfg.model.trust_remote_code,
        config=target_config,
    )

    # QuaRot checkpoints: the draft must use its own unrotated embed/head;
    # the target head (rotated + norm-folded) is still needed for the teacher
    # distribution. Draft leaves are looked up in the draft checkpoint first
    # (they belong to the draft basis), then in the target checkpoint.
    draft_leaves = None
    draft_leaf_keys = None
    draft_leaf_source = None
    for source in (cfg.model.draft_checkpoint_path, cfg.model.target_model_path):
        if not source:
            continue
        found = _draft_leaf_source(source)
        if found is None:
            continue
        leaf_dir, embed_key, head_key, weight_map = found
        try:
            draft_leaves = _load_draft_leaf_parts(
                leaf_dir,
                weight_map,
                embed_key,
                head_key,
                config=getattr(target_parts, "config", target_config),
                device=_device().type,
                dtype=_torch_dtype(cfg),
                trust_remote_code=cfg.model.trust_remote_code,
            )
        except Exception as exc:
            print(
                f"[dflash] could not load draft leaves {(embed_key, head_key)} "
                f"from {leaf_dir}: {type(exc).__name__}: {exc}; "
                "falling back to target leaves",
                flush=True,
            )
            continue
        draft_leaf_keys = (embed_key, head_key)
        draft_leaf_source = leaf_dir
        break

    if draft_leaves is not None:
        # The target embedding is unused by draft training once the draft has
        # its own embedding; release the duplicate copy early.
        del target_parts.embed_tokens

    common = {
        "draft_model": draft_model,
        "target_lm_head": target_parts.lm_head,
        "target_embed_tokens": (
            draft_leaves.embed_tokens
            if draft_leaves is not None
            else target_parts.embed_tokens
        ),
        "mask_token_id": mask_token_id,
        "block_size": int(draft_model.block_size),
        "attention_backend": cfg.training.attention_backend,
        "num_anchors": cfg.training.num_anchors,
        "loss_decay_gamma": cfg.training.loss_decay_gamma,
    }
    model = model_factory(common)
    if draft_leaves is not None:
        model.draft_lm_head = draft_leaves.lm_head
        print(
            f"[dflash] draft uses QuaRot pre-rotation leaves from "
            f"{draft_leaf_source}: embed={draft_leaf_keys[0]} "
            f"head={draft_leaf_keys[1]} (target head kept for teacher logits)",
            flush=True,
        )
    model = model.to(device=_device(), dtype=_torch_dtype(cfg))
    return AlgorithmModelParts(
        model=model,
        capture_layers=list(draft_model.target_layer_ids),
    )


def build_dflash_model(
    cfg: Config,
    draft_model: Any,
    _draft_config: Any,
    _target_config: Any,
    tokenizer: Any,
) -> AlgorithmModelParts:
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel

    return _build_dflash_family_model(
        cfg,
        draft_model,
        tokenizer,
        lambda common: OnlineDFlashModel(
            **common,
            loss_type=cfg.training.loss_type,
            dpace_alpha=cfg.training.dpace_alpha,
        ),
    )


def build_domino_model(
    cfg: Config,
    draft_model: Any,
    _draft_config: Any,
    _target_config: Any,
    tokenizer: Any,
) -> AlgorithmModelParts:
    from specforge.algorithms.common.dflash_family_model import OnlineDominoModel

    return _build_dflash_family_model(
        cfg,
        draft_model,
        tokenizer,
        lambda common: OnlineDominoModel(
            **common,
            shift_label=bool(getattr(draft_model, "shift_label", False)),
        ),
    )


def build_dspark_model(
    cfg: Config,
    draft_model: Any,
    _draft_config: Any,
    _target_config: Any,
    tokenizer: Any,
) -> AlgorithmModelParts:
    from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel

    return _build_dflash_family_model(
        cfg,
        draft_model,
        tokenizer,
        lambda common: OnlineDSparkModel(
            **common,
            dspark_loss_mode=cfg.training.dspark_loss_mode,
            dspark_ce_loss_alpha=cfg.training.dspark_ce_loss_alpha,
            dspark_l1_loss_alpha=cfg.training.dspark_l1_loss_alpha,
            dspark_kl_loss_alpha=cfg.training.dspark_kl_loss_alpha,
            dspark_confidence_head_alpha=(cfg.training.dspark_confidence_head_alpha),
            dspark_opd_loss_alpha=cfg.training.dspark_opd_loss_alpha,
            dspark_opd_forward_weight=cfg.training.dspark_opd_forward_weight,
            dspark_opd_rejected_weight=cfg.training.dspark_opd_rejected_weight,
            dspark_opd_rejected_position_decay=(
                cfg.training.dspark_opd_rejected_position_decay
            ),
            dspark_opd_logprob_min_clamp=(
                cfg.training.dspark_opd_logprob_min_clamp
            ),
            dspark_opd_loss_max_clamp=cfg.training.dspark_opd_loss_max_clamp,
            recompute_loss=cfg.training.recompute_loss,
        ),
        target_config=_target_config,
    )


def eagle3_strategy_kwargs(cfg: Config) -> Dict[str, Any]:
    return {
        "compact_teacher": cfg.training.compact_teacher,
        "compact_teacher_chunk_size": cfg.training.compact_teacher_chunk_size,
    }


def domino_strategy_kwargs(cfg: Config) -> Dict[str, Any]:
    return {
        "lambda_start": cfg.training.lambda_base_start,
        "decay_ratio": cfg.training.lambda_base_decay_ratio,
    }


def dflash_min_loss_tokens(_cfg: Config, draft_config: Any) -> int:
    block_size = getattr(draft_config, "block_size", None)
    if block_size is None:
        method_config = getattr(draft_config, "dflash_config", None) or {}
        block_size = method_config.get("block_size")
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 1
    ):
        raise ValueError(
            "DFlash-family draft config must define a positive integer block_size"
        )
    return 2 * block_size


def populate_dflash_generated_config(
    payload: Dict[str, Any], target_config: Any, _cfg: Config
) -> None:
    from specforge.modeling.draft.dflash import build_target_layer_ids

    target_layers = getattr(target_config, "num_hidden_layers", None)
    if not isinstance(target_layers, int) or target_layers < 1:
        raise ValueError(
            "DFlash auto-generation requires target num_hidden_layers, got "
            f"{target_layers!r}"
        )
    payload["num_target_layers"] = target_layers
    payload["block_size"] = 16
    payload["dflash_config"] = {
        "target_layer_ids": build_target_layer_ids(target_layers, 1)
    }


def apply_dflash_overrides(cfg: Config, draft_config: Any) -> None:
    if cfg.model.draft_num_hidden_layers is None:
        return
    from specforge.modeling.draft.dflash import build_target_layer_ids

    target_layers = int(draft_config.num_target_layers)
    method_config = dict(getattr(draft_config, "dflash_config", None) or {})
    method_config["target_layer_ids"] = build_target_layer_ids(
        target_layers, cfg.model.draft_num_hidden_layers
    )
    draft_config.dflash_config = method_config


__all__ = [
    "AlgorithmModelParts",
    "apply_dflash_overrides",
    "build_dflash_model",
    "build_domino_model",
    "build_dspark_model",
    "build_eagle3_draft",
    "build_eagle3_model",
    "build_peagle_draft",
    "peagle_resume_contract",
    "build_peagle_model",
    "build_registered_draft",
    "dflash_min_loss_tokens",
    "dflash_needs_input_tools",
    "domino_strategy_kwargs",
    "eagle3_strategy_kwargs",
    "populate_dflash_generated_config",
    "resolve_dflash_capture_layers",
    "resolve_eagle_capture_layers",
]
