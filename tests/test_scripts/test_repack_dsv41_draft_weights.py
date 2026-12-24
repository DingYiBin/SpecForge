# coding=utf-8
"""Contract tests for splitting DeepSeek-V4.1 draft weights out of a sharded export."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "scripts" / "repack_dsv41_draft_weights.py"


class RepackDraftWeightsTest(unittest.TestCase):
    def _write_base(self, root: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        shard1 = {
            "layers.0.weight": torch.randn(2, 2),
            "mtp.0.attn.wq_a.weight": torch.randn(2, 2),
            "mtp.0.ffn.experts.0.w1.weight": torch.randn(2, 2),
        }
        shard2 = {
            "head.weight": torch.randn(2, 2),
            "mtp.0.embed.weight": torch.randn(2, 2),
            "mtp.2.head.weight": torch.randn(2, 2),
            "mtp.2.norm.weight": torch.randn(2),
            "mtp.2.markov_head.embed.weight": torch.randn(2, 2),
            "mtp.2.markov_head.head.weight": torch.randn(2, 2),
        }
        save_file(shard1, str(root / "quant_model_weights-00001-of-00002.safetensors"))
        save_file(shard2, str(root / "quant_model_weights-00002-of-00002.safetensors"))
        weight_map = {
            key: "quant_model_weights-00001-of-00002.safetensors"
            for key in shard1
        }
        weight_map.update(
            {
                key: "quant_model_weights-00002-of-00002.safetensors"
                for key in shard2
            }
        )
        with (root / "quant_model_weights.safetensors.index.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump({"metadata": {}, "weight_map": weight_map}, handle)
        (root / "config.json").write_text('{"architectures": []}', encoding="utf-8")
        (root / "quant_model_description.json").write_text("{}", encoding="utf-8")
        return shard1, shard2

    def _run(self, *args: str) -> None:
        subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_split_and_trained_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            split = root / "split"
            final = root / "final"
            base.mkdir()
            original, _ = self._write_base(base)

            self._run(
                "--model-dir", str(base),
                "--output-dir", str(split),
                "--link-mode", "copy",
            )

            index = json.loads(
                (split / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            weight_map = index["weight_map"]
            self.assertTrue(
                all(
                    (split / shard).is_file()
                    for shard in set(weight_map.values())
                )
            )
            for shard in split.glob("quant_model_weights-*.safetensors"):
                with safe_open(str(shard), framework="pt") as handle:
                    mtp_keys = [
                        key for key in handle.keys() if key.startswith("mtp.")
                    ]
                self.assertFalse(
                    any(
                        key not in {
                            "mtp.0.embed.weight",
                            "mtp.2.head.weight",
                        }
                        for key in mtp_keys
                    )
                )
            draft_file = split / "mtp.safetensors"
            self.assertTrue(draft_file.is_file())
            self.assertEqual(list(split.glob("mtp-*.safetensors")), [])
            draft = load_file(str(draft_file))
            self.assertEqual(len(draft), 5)
            self.assertNotIn("mtp.0.embed.weight", draft)
            self.assertNotIn("mtp.2.head.weight", draft)
            self.assertTrue(
                torch.equal(
                    draft["mtp.0.attn.wq_a.weight"],
                    original["mtp.0.attn.wq_a.weight"],
                )
            )

            checkpoint = root / "checkpoint.pt"
            torch.save(
                {
                    "draft_state_dict": {
                        "mtp.0.attn.wq_a.weight": torch.ones(2, 2) * 7,
                        "mtp.0.ffn.expert_groups.0.experts.0.w1.weight": (
                            torch.ones(2, 2) * 8
                        ),
                        "mtp.2.norm.weight": torch.ones(2) * 9,
                        "mtp.2.markov_head.markov_w1.weight": torch.ones(2, 2) * 10,
                        "mtp.2.markov_head.markov_w2.weight": torch.ones(2, 2) * 11,
                    }
                },
                str(checkpoint),
            )
            self._run(
                "--model-dir", str(split),
                "--output-dir", str(final),
                "--link-mode", "copy",
                "--trained-checkpoint", str(checkpoint),
            )
            final_draft = load_file(str(final / "mtp.safetensors"))
            self.assertEqual(len(final_draft), 5)
            self.assertTrue(
                torch.equal(final_draft["mtp.0.ffn.experts.0.w1.weight"], torch.ones(2, 2) * 8)
            )
            self.assertTrue(
                torch.equal(final_draft["mtp.2.markov_head.embed.weight"], torch.ones(2, 2) * 10)
            )
            self.assertTrue(
                torch.equal(final_draft["mtp.2.markov_head.head.weight"], torch.ones(2, 2) * 11)
            )
            # Base-only draft leaves survive in the base shards.
            base_draft = {}
            for shard in final.glob("quant_model_weights-*.safetensors"):
                with safe_open(str(shard), framework="pt") as handle:
                    for key in handle.keys():
                        if key.startswith("mtp."):
                            base_draft[key] = handle.get_tensor(key)
            self.assertIn("mtp.0.embed.weight", base_draft)
            self.assertIn("mtp.2.head.weight", base_draft)


if __name__ == "__main__":
    unittest.main()
