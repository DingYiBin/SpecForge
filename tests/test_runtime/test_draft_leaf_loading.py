# coding=utf-8
"""DeepSeek-V4.1 QuaRot exports carry draft-owned, pre-rotation embed/head."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from specforge.algorithms.model_providers import (
    _draft_leaf_source,
    _load_draft_leaf_parts,
)


class DraftLeafLoadingTest(unittest.TestCase):
    def _write_checkpoint(self, root: Path, *, with_leaves: bool) -> None:
        vocab, hidden = 8, 4
        tensors = {
            "head.weight": torch.randn(vocab, hidden),
            "embed.weight": torch.randn(vocab, hidden),
        }
        if with_leaves:
            tensors["mtp.0.embed.weight"] = torch.randn(vocab, hidden)
            tensors["mtp.2.head.weight"] = torch.randn(vocab, hidden)
        save_file(tensors, str(root / "model.safetensors"))
        index = {
            "weight_map": {
                key: "model.safetensors" for key in tensors
            }
        }
        (root / "model.safetensors.index.json").write_text(
            json.dumps(index), encoding="utf-8"
        )

    def test_finds_and_loads_unrotated_draft_leaves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_checkpoint(root, with_leaves=True)
            found = _draft_leaf_source(str(root))
            self.assertIsNotNone(found)
            model_dir, embed_key, head_key, weight_map = found
            self.assertEqual(embed_key, "mtp.0.embed.weight")
            self.assertEqual(head_key, "mtp.2.head.weight")

            config = SimpleNamespace(
                vocab_size=8,
                hidden_size=4,
                pad_token_id=0,
                tie_word_embeddings=False,
            )
            parts = _load_draft_leaf_parts(
                model_dir,
                weight_map,
                embed_key,
                head_key,
                config=config,
                device="cpu",
                dtype=torch.float32,
                trust_remote_code=False,
            )

            from safetensors import safe_open

            with safe_open(
                str(root / "model.safetensors"), framework="pt"
            ) as handle:
                expected_embed = handle.get_tensor(embed_key)
                expected_head = handle.get_tensor(head_key)
            self.assertTrue(
                torch.equal(parts.embed_tokens.weight, expected_embed)
            )
            self.assertTrue(torch.equal(parts.lm_head.weight, expected_head))
            self.assertFalse(parts.lm_head.weight.requires_grad)

    def test_checkpoint_without_draft_leaves_has_no_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_checkpoint(root, with_leaves=False)
            self.assertIsNone(_draft_leaf_source(str(root)))


if __name__ == "__main__":
    unittest.main()
