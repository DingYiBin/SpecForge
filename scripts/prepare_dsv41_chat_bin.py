#!/usr/bin/env python3
# coding=utf-8
"""Build DS4.1 chat-template train/validation int32 token bins.

The two source datasets (open-perfectblend and train_3.5M_CN) use ShareGPT
row shapes. This script normalizes their roles, applies the official
DeepSeek-V4.1 chat template, shuffles whole conversations, and concatenates the
token ids into flat little-endian int32 files for DSpark windowed-online data.

Outputs under ``--output-dir``::

    train.bin / val.bin          flat little-endian int32 token streams
    train.idx / val.idx          optional little-endian int64 example offsets
    metadata.json                counts, seeds, template mode, token totals

The bin itself is the ``data.parent_bin_path`` consumed by
``examples/configs/deepseek-v4.1-flash-dspark-windowed-online.yaml``. Each
conversation starts with the template BOS and ends with the template EOS; no
extra delimiter is added between examples.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

DEFAULT_OPEN_PERFECTBLEND = "/mnt/d/datasets/open-perfectblend"
DEFAULT_CN_JSON = "/mnt/d/datasets/train_3.5M_CN/train_3.5M_CN.json"
DEFAULT_OUTPUT_DIR = "cache/dsv41-windowed"

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "chatgpt": "assistant",
    "bing": "assistant",
    "bard": "assistant",
    "system": "system",
}
TOKEN_DTYPE = np.dtype("<i4")
INDEX_DTYPE = np.dtype("<i8")
WRITE_CHUNK_TOKENS = 1 << 20


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        required=True,
        help=(
            "DeepSeek-V4.1 model directory with tokenizer.json and "
            "chat_template.jinja"
        ),
    )
    parser.add_argument(
        "--open-perfectblend-path",
        default=DEFAULT_OPEN_PERFECTBLEND,
        help="open-perfectblend directory or parquet file (empty = skip)",
    )
    parser.add_argument(
        "--cn-path",
        default=DEFAULT_CN_JSON,
        help="train_3.5M_CN JSONL file or directory (empty = skip)",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="directory for train/val bins and metadata.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.02,
        help="per-dataset validation fraction when --val-samples-per-dataset is unset",
    )
    parser.add_argument(
        "--val-samples-per-dataset",
        type=int,
        nargs="+",
        metavar="N",
        default=None,
        help=(
            "exact validation rows: one value applies to both datasets; two "
            "values are open-perfectblend then train_3.5M_CN; 0 = none "
            "(overrides --validation-ratio)"
        ),
    )
    parser.add_argument(
        "--train-samples-per-dataset",
        type=int,
        nargs="+",
        metavar="N",
        default=None,
        help=(
            "exact train rows after the validation split: one value applies "
            "to both datasets; two values are open-perfectblend then "
            "train_3.5M_CN; 0/unset = all remaining"
        ),
    )
    parser.add_argument(
        "--thinking-mode",
        choices=("chat", "thinking"),
        default="chat",
        help=(
            "DS4.1 template thinking_mode. chat closes the thinking block "
            "immediately; the source datasets have no reasoning_content, so "
            "chat is the default."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        help=(
            "DS4.1 reasoning_effort alias or integer budget (only used in "
            "thinking mode)"
        ),
    )
    parser.add_argument(
        "--write-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also write train.idx/val.idx with little-endian int64 example offsets",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="optional Hugging Face datasets cache directory",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="pass trust_remote_code when loading the tokenizer",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=10,
        help="print at most this many per-example template/tokenizer errors",
    )
    args = parser.parse_args(argv)
    for flag, values in (
        ("--val-samples-per-dataset", args.val_samples_per_dataset),
        ("--train-samples-per-dataset", args.train_samples_per_dataset),
    ):
        if values is None:
            continue
        if len(values) not in (1, 2):
            parser.error(f"{flag} accepts one value or two values, got {len(values)}")
        if any(value < 0 for value in values):
            parser.error(f"{flag} values must be >= 0")
    return args


def _expand_sample_counts(
    values: Optional[Sequence[int]],
    source_labels: Sequence[str],
    *,
    flag: str,
) -> Dict[str, Optional[int]]:
    """Map one/two CLI values onto the active source datasets.

    One value means the same count for every active dataset. Two values are
    ordered ``open_perfectblend`` then ``train_3.5M_CN``; a source that is not
    active simply ignores its positional slot.
    """

    if values is None:
        return {label: None for label in source_labels}
    if len(values) == 1:
        return {label: int(values[0]) for label in source_labels}
    if len(values) == 2:
        by_label = {
            "open_perfectblend": int(values[0]),
            "train_3.5M_CN": int(values[1]),
        }
        return {label: by_label[label] for label in source_labels}
    raise ValueError(
        f"{flag} accepts one value (both datasets) or two values "
        f"(open_perfectblend then train_3.5M_CN), got {len(values)}"
    )


def normalize_messages(conversations: Any) -> Optional[List[Dict[str, Any]]]:
    """Convert ShareGPT ``conversations`` into OpenAI-style messages.

    Returns None for rows that cannot form a useful training conversation:
    malformed rows, unknown roles, empty user/assistant content, or rows whose
    last message is not an assistant turn.
    """

    if not isinstance(conversations, list) or not conversations:
        return None
    messages: List[Dict[str, Any]] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            return None
        raw_role = turn.get("from", turn.get("role"))
        content = turn.get("value", turn.get("content"))
        if not isinstance(raw_role, str) or not isinstance(content, str):
            return None
        role = ROLE_MAP.get(raw_role.lower())
        if role is None:
            return None
        # Empty user/assistant turns are not useful SFT targets and can create
        # malformed prompt boundaries. Empty system messages can be dropped.
        if role != "system" and not content.strip():
            return None
        if role == "system" and not content.strip():
            continue
        message: Dict[str, Any] = {"role": role, "content": content}
        reasoning = turn.get("reasoning_content", turn.get("thinking"))
        if isinstance(reasoning, str) and reasoning:
            message["reasoning_content"] = reasoning
        messages.append(message)
    if not messages or messages[-1]["role"] != "assistant":
        return None
    if not any(message["role"] == "assistant" for message in messages):
        return None
    return messages


def _load_parquet_source(path: str, cache_dir: Optional[str]):
    from datasets import load_dataset

    source = Path(path).expanduser()
    if source.is_dir():
        return load_dataset(
            "parquet",
            data_dir=str(source),
            split="train",
            cache_dir=cache_dir,
        )
    return load_dataset(
        "parquet",
        data_files={"train": str(source)},
        split="train",
        cache_dir=cache_dir,
    )


def _load_json_source(path: str, cache_dir: Optional[str]):
    from datasets import load_dataset

    source = Path(path).expanduser()
    if source.is_dir():
        files = sorted(
            str(item)
            for item in source.iterdir()
            if item.suffix.lower() in {".json", ".jsonl"}
        )
        if not files:
            raise FileNotFoundError(f"no .json/.jsonl files under {source}")
        data_files = {"train": files}
    else:
        data_files = {"train": str(source)}
    # The train_3.5M_CN checkpoint is newline-delimited JSON even though its
    # suffix is .json; datasets' json builder accepts both that and a JSON array.
    return load_dataset(
        "json",
        data_files=data_files,
        split="train",
        cache_dir=cache_dir,
    )


def _select_splits(
    dataset,
    *,
    seed: int,
    validation_ratio: float,
    val_samples: Optional[int],
    train_samples: Optional[int],
    label: str,
):
    """Shuffle one source and return (train, validation) disjoint selections."""

    total = len(dataset)
    shuffled = dataset.shuffle(seed=seed)
    if val_samples is None:
        if not 0.0 <= validation_ratio < 1.0:
            raise ValueError(
                f"--validation-ratio must be in [0, 1), got {validation_ratio}"
            )
        val_count = int(round(total * validation_ratio))
    else:
        if val_samples < 0:
            raise ValueError("--val-samples-per-dataset must be >= 0")
        val_count = int(val_samples)
    val_count = min(val_count, total)
    remaining = total - val_count
    train_count = remaining if train_samples in (None, 0) else int(train_samples)
    if train_count < 0:
        raise ValueError("--train-samples-per-dataset must be >= 0")
    train_count = min(train_count, remaining)

    val_ds = (
        shuffled.select(range(val_count)) if val_count > 0 else None
    )
    train_ds = (
        shuffled.select(range(val_count, val_count + train_count))
        if train_count > 0
        else None
    )
    print(
        f"{label}: source={total} train={train_count} val={val_count} "
        f"(seed={seed})",
        flush=True,
    )
    return train_ds, val_ds


def _combine(sources: Sequence[Tuple[str, Any]], *, seed: int):
    from datasets import concatenate_datasets

    parts = [dataset for _, dataset in sources if dataset is not None and len(dataset)]
    if not parts:
        return None
    combined = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
    return combined.shuffle(seed=seed)


def _render_example(
    tokenizer,
    row: Dict[str, Any],
    *,
    thinking_mode: str,
    reasoning_effort: str,
) -> Optional[List[int]]:
    conversations = row.get("conversations") if isinstance(row, dict) else None
    messages = normalize_messages(conversations)
    if messages is None:
        return None
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
    )
    if not isinstance(prompt, str) or not prompt:
        return None
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not token_ids:
        return None
    return [int(token) for token in token_ids]


def _write_split(
    dataset,
    *,
    label: str,
    bin_path: Path,
    idx_path: Optional[Path],
    tokenizer,
    thinking_mode: str,
    reasoning_effort: str,
    max_errors: int,
) -> Dict[str, Any]:
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    token_buffer: List[int] = []
    index_buffer: List[int] = []
    total_tokens = 0
    written = 0
    skipped = 0
    errors = 0
    started = time.monotonic()

    idx_handle = idx_path.open("wb") if idx_path is not None else None
    try:
        if idx_handle is not None:
            np.asarray([0], dtype=INDEX_DTYPE).tofile(idx_handle)
        with bin_path.open("wb") as bin_handle:
            for row in tqdm(dataset, desc=label, unit="examples"):
                try:
                    token_ids = _render_example(
                        tokenizer,
                        row,
                        thinking_mode=thinking_mode,
                        reasoning_effort=reasoning_effort,
                    )
                except Exception as exc:  # bad template/content row: skip, keep going
                    errors += 1
                    if errors <= max_errors:
                        print(
                            f"[{label}] template/tokenizer error: "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    skipped += 1
                    continue
                if token_ids is None:
                    skipped += 1
                    continue
                total_tokens += len(token_ids)
                token_buffer.extend(token_ids)
                index_buffer.append(total_tokens)
                written += 1
                if len(token_buffer) >= WRITE_CHUNK_TOKENS:
                    np.asarray(token_buffer, dtype=TOKEN_DTYPE).tofile(bin_handle)
                    token_buffer.clear()
                if idx_handle is not None and len(index_buffer) >= 100_000:
                    np.asarray(index_buffer, dtype=INDEX_DTYPE).tofile(idx_handle)
                    index_buffer.clear()
            if token_buffer:
                np.asarray(token_buffer, dtype=TOKEN_DTYPE).tofile(bin_handle)
            if idx_handle is not None and index_buffer:
                np.asarray(index_buffer, dtype=INDEX_DTYPE).tofile(idx_handle)
    finally:
        if idx_handle is not None:
            idx_handle.close()

    if written == 0 and errors > 0:
        raise RuntimeError(
            f"{label}: no examples written; {errors} template/tokenizer errors "
            f"(see the first {max_errors} messages above)"
        )
    elapsed = time.monotonic() - started
    print(
        f"{label}: wrote {written} examples, {total_tokens} tokens, "
        f"skipped {skipped} (errors={errors}) in {elapsed:.1f}s -> {bin_path}",
        flush=True,
    )
    return {
        "examples": written,
        "tokens": total_tokens,
        "skipped": skipped,
        "errors": errors,
        "bin": str(bin_path),
        "idx": str(idx_path) if idx_path is not None else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.open_perfectblend_path and not args.cn_path:
        raise ValueError("at least one dataset path must be non-empty")
    try:
        import jinja2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "the DeepSeek-V4.1 chat template requires jinja2; install it in the "
            "SpecForge environment before running this script"
        ) from exc

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "tokenizer has no chat_template; pass a DeepSeek-V4.1 model directory "
            "containing chat_template.jinja"
        )

    train_parts: List[Tuple[str, Any]] = []
    val_parts: List[Tuple[str, Any]] = []
    sources_meta: Dict[str, Any] = {}
    # Load sequentially so the two large Arrow datasets do not coexist in RAM
    # longer than necessary; each is immediately reduced to its split views.
    source_specs = []
    if args.open_perfectblend_path:
        source_specs.append(
            (
                "open_perfectblend",
                args.open_perfectblend_path,
                _load_parquet_source,
            )
        )
    if args.cn_path:
        source_specs.append(
            ("train_3.5M_CN", args.cn_path, _load_json_source)
        )
    source_labels = [label for label, _, _ in source_specs]
    train_counts = _expand_sample_counts(
        args.train_samples_per_dataset,
        source_labels,
        flag="--train-samples-per-dataset",
    )
    val_counts = _expand_sample_counts(
        args.val_samples_per_dataset,
        source_labels,
        flag="--val-samples-per-dataset",
    )
    for index, (label, path, loader) in enumerate(source_specs):
        print(f"loading {label}: {path}", flush=True)
        dataset = loader(path, args.cache_dir)
        if "conversations" not in dataset.column_names:
            raise ValueError(
                f"{label} has no 'conversations' column; got {dataset.column_names}"
            )
        drop_columns = [
            column for column in dataset.column_names if column != "conversations"
        ]
        if drop_columns:
            dataset = dataset.remove_columns(drop_columns)
        train_ds, val_ds = _select_splits(
            dataset,
            seed=args.seed + index,
            validation_ratio=args.validation_ratio,
            val_samples=val_counts[label],
            train_samples=train_counts[label],
            label=label,
        )
        if train_ds is not None:
            train_parts.append((label, train_ds))
        if val_ds is not None:
            val_parts.append((label, val_ds))
        sources_meta[label] = {
            "path": str(path),
            "rows": len(dataset),
            "train_rows": len(train_ds) if train_ds is not None else 0,
            "val_rows": len(val_ds) if val_ds is not None else 0,
        }
        del dataset

    train_dataset = _combine(train_parts, seed=args.seed + 101)
    val_dataset = _combine(val_parts, seed=args.seed + 202)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata: Dict[str, Any] = {
        "model_path": str(Path(args.model_path).expanduser()),
        "sources": sources_meta,
        "seed": args.seed,
        "validation_ratio": args.validation_ratio,
        "val_samples_per_dataset": args.val_samples_per_dataset,
        "train_samples_per_dataset": args.train_samples_per_dataset,
        "train_sample_counts": train_counts,
        "val_sample_counts": val_counts,
        "thinking_mode": args.thinking_mode,
        "reasoning_effort": args.reasoning_effort,
        "token_dtype": "<i4",
        "index_dtype": "<i8",
        "shuffle_level": "conversation_examples",
    }
    split_results: Dict[str, Any] = {}
    for split, dataset in (("train", train_dataset), ("val", val_dataset)):
        if dataset is None or len(dataset) == 0:
            print(f"{split}: empty selection; no bin written", flush=True)
            continue
        bin_path = output_dir / f"{split}.bin"
        idx_path = output_dir / f"{split}.idx" if args.write_index else None
        split_results[split] = _write_split(
            dataset,
            label=split,
            bin_path=bin_path,
            idx_path=idx_path,
            tokenizer=tokenizer,
            thinking_mode=args.thinking_mode,
            reasoning_effort=args.reasoning_effort,
            max_errors=args.max_errors,
        )
    metadata["splits"] = split_results
    metadata["output_dir"] = str(output_dir)
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"metadata -> {metadata_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
