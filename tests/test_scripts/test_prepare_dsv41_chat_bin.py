# coding=utf-8
"""Unit tests for the DS4.1 chat-template token bin builder."""

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from scripts import prepare_dsv41_chat_bin as builder


class _FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def shuffle(self, seed):
        rows = list(self.rows)
        random.Random(seed).shuffle(rows)
        return _FakeDataset(rows)

    def select(self, indices):
        return _FakeDataset([self.rows[index] for index in indices])


class _FakeTokenizer:
    def __init__(self):
        self.template_calls = []
        self.encode_calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return "|".join(message["content"] for message in messages)

    def __call__(self, prompt, **kwargs):
        self.encode_calls.append((prompt, kwargs))
        return {"input_ids": [len(prompt), 7]}


class SampleCountArgsTest(unittest.TestCase):
    def test_parse_accepts_one_or_two_values_per_split(self):
        args = builder.parse_args(
            [
                "--model-path",
                "model",
                "--train-samples-per-dataset",
                "100",
                "--val-samples-per-dataset",
                "10",
                "20",
            ]
        )
        self.assertEqual(args.train_samples_per_dataset, [100])
        self.assertEqual(args.val_samples_per_dataset, [10, 20])

    def test_parse_rejects_more_than_two_values(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            builder.parse_args(
                [
                    "--model-path",
                    "model",
                    "--train-samples-per-dataset",
                    "1",
                    "2",
                    "3",
                ]
            )

    def test_expand_maps_two_values_by_dataset_name(self):
        labels = ["open_perfectblend", "train_3.5M_CN"]
        self.assertEqual(
            builder._expand_sample_counts([100], labels, flag="x"),
            {"open_perfectblend": 100, "train_3.5M_CN": 100},
        )
        self.assertEqual(
            builder._expand_sample_counts([100, 200], labels, flag="x"),
            {"open_perfectblend": 100, "train_3.5M_CN": 200},
        )
        self.assertEqual(
            builder._expand_sample_counts(
                [100, 200], ["train_3.5M_CN"], flag="x"
            ),
            {"train_3.5M_CN": 200},
        )


class NormalizeMessagesTest(unittest.TestCase):
    def test_sharegpt_roles_and_reasoning_are_normalized(self):
        messages = builder.normalize_messages(
            [
                {"from": "human", "value": "问题"},
                {
                    "from": "gpt",
                    "value": "回答",
                    "reasoning_content": "思考",
                },
            ]
        )
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "问题"},
                {
                    "role": "assistant",
                    "content": "回答",
                    "reasoning_content": "思考",
                },
            ],
        )

    def test_invalid_or_unfinished_rows_are_skipped(self):
        self.assertIsNone(builder.normalize_messages(None))
        self.assertIsNone(
            builder.normalize_messages(
                [{"from": "human", "value": "问题"}]
            )
        )
        self.assertIsNone(
            builder.normalize_messages(
                [
                    {"from": "human", "value": "问题"},
                    {"from": "gpt", "value": "回答"},
                    {"from": "human", "value": "未回答"},
                ]
            )
        )
        self.assertIsNone(
            builder.normalize_messages(
                [
                    {"from": "unknown", "value": "x"},
                    {"from": "gpt", "value": "回答"},
                ]
            )
        )

    def test_empty_system_message_is_dropped(self):
        messages = builder.normalize_messages(
            [
                {"from": "system", "value": "   "},
                {"from": "human", "value": "问题"},
                {"from": "gpt", "value": "回答"},
            ]
        )
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "问题"},
                {"role": "assistant", "content": "回答"},
            ],
        )


class SelectAndWriteTest(unittest.TestCase):
    def test_split_uses_disjoint_train_and_validation_rows(self):
        dataset = _FakeDataset(range(10))
        train, val = builder._select_splits(
            dataset,
            seed=7,
            validation_ratio=0.2,
            val_samples=None,
            train_samples=5,
            label="unit",
        )
        self.assertEqual(len(val), 2)
        self.assertEqual(len(train), 5)
        self.assertTrue(set(train.rows).isdisjoint(val.rows))

    def test_render_and_write_split_bin_plus_index(self):
        tokenizer = _FakeTokenizer()
        rows = [
            {
                "conversations": [
                    {"from": "human", "value": "问题"},
                    {"from": "gpt", "value": "回答"},
                ]
            },
            {
                "conversations": [
                    {"from": "human", "value": "问题2"},
                    {"from": "gpt", "value": "回答2"},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            bin_path = Path(directory) / "train.bin"
            idx_path = Path(directory) / "train.idx"
            result = builder._write_split(
                rows,
                label="unit",
                bin_path=bin_path,
                idx_path=idx_path,
                tokenizer=tokenizer,
                thinking_mode="chat",
                reasoning_effort="high",
                max_errors=2,
            )

            self.assertEqual(result["examples"], 2)
            self.assertEqual(result["tokens"], 4)
            self.assertEqual(
                np.fromfile(bin_path, dtype="<i4").tolist(), [5, 7, 7, 7]
            )
            self.assertEqual(
                np.fromfile(idx_path, dtype="<i8").tolist(), [0, 2, 4]
            )
        self.assertEqual(len(tokenizer.template_calls), 2)
        _, template_kwargs = tokenizer.template_calls[0]
        self.assertEqual(template_kwargs["thinking_mode"], "chat")
        self.assertFalse(template_kwargs["add_generation_prompt"])
        _, tokenizer_kwargs = tokenizer.encode_calls[0]
        self.assertFalse(tokenizer_kwargs["add_special_tokens"])

    def test_all_template_errors_fail_the_split(self):
        class _BrokenTokenizer(_FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                raise RuntimeError("bad template")

        row = {
            "conversations": [
                {"from": "human", "value": "问题"},
                {"from": "gpt", "value": "回答"},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "no examples written"):
                builder._write_split(
                    [row],
                    label="unit",
                    bin_path=Path(directory) / "train.bin",
                    idx_path=None,
                    tokenizer=_BrokenTokenizer(),
                    thinking_mode="chat",
                    reasoning_effort="high",
                    max_errors=1,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
