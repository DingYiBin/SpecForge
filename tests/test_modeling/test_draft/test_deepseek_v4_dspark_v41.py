# coding=utf-8
"""DeepSeek-V4.1 DSpark draft architecture and loading tests.

The V4.1 MTP layers differ from V4 in three ways that affect training:
single-pass (lagged) mHC with no learned HC head, no q-head RMSNorm, and a
smaller draft MoE. These tests pin the forward semantics and checkpoint names.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from specforge.modeling.auto import AutoDraftModelConfig
from specforge.modeling.draft.deepseek_v4_dspark import (
    DeepseekV4DSparkConfig,
    DeepseekV4DSparkDraftModel,
    load_deepseek_v4_dspark_hf_weights,
    remap_checkpoint_keys_for_hf_export,
    resolve_dspark_target_attn_input,
)


def _rope_parameters() -> dict:
    return {
        "main": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.5,
        },
        "compress": {
            "rope_type": "yarn",
            "rope_theta": 160000,
            "factor": 16,
            "original_max_position_embeddings": 32,
            "beta_fast": 32,
            "beta_slow": 1,
            "partial_rotary_factor": 0.5,
        },
    }


def _tiny_config(*, v41: bool, num_stages: int = 2, target_layer_ids=(0, 1)):
    # The target has more routed experts than the V4.1 draft. The override must
    # win when the draft MoE is built.
    common = dict(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        n_shared_experts=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        max_position_embeddings=512,
        rope_theta=10000,
        compress_rope_theta=160000,
        hc_mult=4,
        hc_sinkhorn_iters=2,
        hc_eps=1e-6,
        swiglu_limit=10.0,
        sliding_window=8,
        o_groups=2,
        o_lora_rank=4,
        index_n_heads=2,
        index_head_dim=4,
        index_topk=4,
        num_nextn_predict_layers=num_stages,
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
        rope_parameters=_rope_parameters(),
        attention_bias=False,
        attention_dropout=0.0,
        dtype="float32",
        moe_train_group_size=2,
        dflash_config={
            "block_size": 2,
            "markov_rank": 4,
            "mask_token_id": 31,
            "num_layers": num_stages,
            "projector_type": "dspark",
            "target_layer_ids": list(target_layer_ids),
        },
    )
    if v41:
        common.update(
            n_routed_experts=4,
            num_experts_per_tok=2,
            dspark_n_routed_experts=2,
            dspark_num_experts_per_tok=1,
            q_head_norm=False,
            hc_pre_from_prev_sublayer=True,
            dspark_target_attn_input=True,
        )
    else:
        common.update(n_routed_experts=2, num_experts_per_tok=2)
    return DeepseekV4DSparkConfig(**common)


def _mhc_mixes(streams, fn, base, scale, *, eps, norm_eps, sinkhorn_iters):
    """Independent implementation of the DeepSeek-V4.1 hc_mixes equations."""
    hc_mult = streams.shape[-2]
    flat = streams.flatten(start_dim=2).float()
    flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    pre_w, post_w, comb_w = F.linear(flat, fn.float()).split(
        [hc_mult, hc_mult, hc_mult * hc_mult], dim=-1
    )
    pre_b, post_b, comb_b = base.float().split(
        [hc_mult, hc_mult, hc_mult * hc_mult]
    )
    pre_scale, post_scale, comb_scale = scale.float().unbind(0)
    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + eps
    post = torch.sigmoid(post_w * post_scale + post_b) * 2.0
    comb = (
        comb_w.view(*comb_w.shape[:-1], hc_mult, hc_mult) * comb_scale
        + comb_b.view(hc_mult, hc_mult)
    )
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def _mhc_pre(streams, pre_mix):
    return (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=2).to(streams.dtype)


def _mhc_post(update, streams, post, comb):
    y = post.unsqueeze(-1) * update.float().unsqueeze(-2)
    y = y + torch.sum(comb.unsqueeze(-1) * streams.float().unsqueeze(-2), dim=2)
    return y.to(streams.dtype)


class _IdentityAttention(nn.Module):
    def forward(self, hidden, target_hidden, position_ids, attention_mask):
        del target_hidden, position_ids, attention_mask
        return hidden


class _ScaleFFN(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, hidden):
        return hidden * self.scale


def _reference_v41_stage(stage, streams, incoming_pre_mix, *, target_hidden):
    """Reference composition for one V4.1 draft stage."""
    attn_pre, attn_post, attn_comb = _mhc_mixes(
        streams,
        stage.hc_attn_fn,
        stage.hc_attn_base,
        stage.hc_attn_scale,
        eps=stage.hc_eps,
        norm_eps=stage.rms_norm_eps,
        sinkhorn_iters=stage.hc_sinkhorn_iters,
    )
    attn_input = _mhc_pre(streams, incoming_pre_mix)
    attn_output = stage.attn(
        stage.attn_norm(attn_input), target_hidden, None, None
    )
    streams = _mhc_post(attn_output, streams, attn_post, attn_comb)

    ffn_pre, ffn_post, ffn_comb = _mhc_mixes(
        streams,
        stage.hc_ffn_fn,
        stage.hc_ffn_base,
        stage.hc_ffn_scale,
        eps=stage.hc_eps,
        norm_eps=stage.rms_norm_eps,
        sinkhorn_iters=stage.hc_sinkhorn_iters,
    )
    ffn_input = _mhc_pre(streams, attn_pre)
    ffn_output = stage.ffn(stage.ffn_norm(ffn_input))
    streams = _mhc_post(ffn_output, streams, ffn_post, ffn_comb)
    return streams, ffn_pre


class DeepseekV4DSparkV41Test(unittest.TestCase):
    def test_v41_flags_and_moe_override(self):
        v41 = DeepseekV4DSparkDraftModel(_tiny_config(v41=True))
        baseline = DeepseekV4DSparkDraftModel(_tiny_config(v41=False))

        self.assertIsNone(v41.mtp[0].attn.q_head_norm)
        self.assertIsNotNone(baseline.mtp[0].attn.q_head_norm)
        self.assertEqual(v41.mtp[0].ffn.gate.weight.shape[0], 2)
        self.assertEqual(v41.mtp[0].ffn.gate.top_k, 1)
        self.assertEqual(baseline.mtp[0].ffn.gate.weight.shape[0], 2)
        self.assertEqual(baseline.mtp[0].ffn.gate.top_k, 2)
        self.assertFalse(hasattr(v41.final_stage, "hc_head_fn"))
        self.assertTrue(hasattr(baseline.final_stage, "hc_head_fn"))
        self.assertTrue(v41.hc_pre_from_prev_sublayer)
        self.assertTrue(v41.target_attn_input)
        self.assertFalse(baseline.hc_pre_from_prev_sublayer)
        self.assertFalse(baseline.target_attn_input)
        self.assertFalse(any("hc_head" in key for key in v41.state_dict()))

    def test_lagged_mhc_stage_matches_official_equations(self):
        torch.manual_seed(0)
        model = DeepseekV4DSparkDraftModel(_tiny_config(v41=True))
        stage = model.mtp[0]
        stage.attn = _IdentityAttention()
        stage.ffn = _ScaleFFN(0.5)
        streams = torch.randn(2, 3, 4, 16)
        incoming_pre_mix = torch.softmax(torch.randn(2, 3, 4), dim=-1)
        target_hidden = torch.randn(2, 3, 16)

        actual_streams, actual_pre = stage(
            streams,
            target_hidden,
            position_ids=None,
            attention_mask=None,
            pre_mix=incoming_pre_mix,
        )
        expected_streams, expected_pre = _reference_v41_stage(
            stage, streams, incoming_pre_mix, target_hidden=target_hidden
        )
        torch.testing.assert_close(
            actual_streams, expected_streams, atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(actual_pre, expected_pre, atol=1e-5, rtol=1e-5)

    def test_model_uses_identity_initial_pre_mix_and_last_pre_mix_head(self):
        torch.manual_seed(1)
        model = DeepseekV4DSparkDraftModel(
            _tiny_config(v41=True, num_stages=1, target_layer_ids=(0,))
        )
        stage = model.mtp[0]
        stage.attn = _IdentityAttention()
        stage.ffn = _ScaleFFN(0.25)
        batch, context, query, hidden = 2, 3, 4, 16
        noise = torch.randn(batch, query, hidden)
        target_hidden = torch.randn(batch, context, hidden)
        position_ids = torch.arange(context + query).unsqueeze(0).expand(batch, -1)
        attention_mask = torch.ones(batch, 1, query, context + query, dtype=torch.bool)

        actual = model(
            position_ids=position_ids,
            noise_embedding=noise,
            target_hidden=target_hidden,
            attention_mask=attention_mask,
        )

        projected_target = stage.main_norm(stage.main_proj(target_hidden))
        streams = noise.unsqueeze(-2).expand(-1, -1, 4, -1)
        initial_pre_mix = torch.zeros(batch, query, 4)
        initial_pre_mix[..., 0] = 1.0
        streams, pre_mix = _reference_v41_stage(
            stage, streams, initial_pre_mix, target_hidden=projected_target
        )
        expected = stage.norm(_mhc_pre(streams, pre_mix))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_loader_maps_v41_markov_head_names(self):
        torch.manual_seed(2)
        model = DeepseekV4DSparkDraftModel(_tiny_config(v41=True))
        original = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if key.startswith("mtp.")
        }
        checkpoint = remap_checkpoint_keys_for_hf_export(
            original, 2, markov_head_embed_names=True
        )
        self.assertIn("mtp.1.markov_head.embed.weight", checkpoint)
        self.assertIn("mtp.1.markov_head.head.weight", checkpoint)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(checkpoint, root / "model.safetensors")
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            key: "model.safetensors" for key in checkpoint
                        }
                    }
                ),
                encoding="utf-8",
            )
            for parameter in model.parameters():
                parameter.data.add_(1.0)
            loaded, missing = load_deepseek_v4_dspark_hf_weights(
                model, str(root), group_size=2
            )
        self.assertEqual(loaded, len(original))
        self.assertEqual(missing, ())
        torch.testing.assert_close(
            model.final_stage.markov_head.markov_w1.weight,
            original["mtp.1.markov_head.markov_w1.weight"],
        )
        torch.testing.assert_close(
            model.final_stage.markov_head.markov_w2.weight,
            original["mtp.1.markov_head.markov_w2.weight"],
        )

    def test_online_dspark_wrapper_forward_backward(self):
        from specforge.algorithms.common.dflash_family_model import OnlineDSparkModel

        torch.manual_seed(3)
        draft = DeepseekV4DSparkDraftModel(_tiny_config(v41=True))
        lm_head = nn.Linear(16, 32, bias=False)
        embed = nn.Embedding(32, 16)
        model = OnlineDSparkModel(
            draft_model=draft,
            target_lm_head=lm_head,
            target_embed_tokens=embed,
            mask_token_id=31,
            block_size=2,
            attention_backend="sdpa",
            num_anchors=2,
            loss_decay_gamma=4.0,
            dspark_ce_loss_alpha=0.1,
            dspark_l1_loss_alpha=0.9,
            dspark_confidence_head_alpha=1.0,
        )
        batch, seq_len = 2, 16
        loss, _accuracy, metrics = model(
            input_ids=torch.randint(0, 32, (batch, seq_len)),
            hidden_states=torch.randn(batch, seq_len, 32),
            loss_mask=torch.ones(batch, seq_len, dtype=torch.long),
            target_last_hidden_states=torch.randn(batch, seq_len, 16),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("ce_loss", metrics)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in draft.parameters()))

    def test_target_attn_input_resolution(self):
        self.assertTrue(
            resolve_dspark_target_attn_input(
                SimpleNamespace(model_type="deepseek_v41")
            )
        )
        self.assertTrue(
            resolve_dspark_target_attn_input(
                SimpleNamespace(
                    text_config=SimpleNamespace(model_type="deepseek_v41_text")
                )
            )
        )
        self.assertTrue(
            resolve_dspark_target_attn_input(SimpleNamespace(hc_shifted=True))
        )
        self.assertFalse(
            resolve_dspark_target_attn_input(
                SimpleNamespace(model_type="deepseek_v4")
            )
        )
        self.assertFalse(
            resolve_dspark_target_attn_input(
                SimpleNamespace(
                    model_type="deepseek_v41",
                    dspark_target_attn_input=False,
                )
            )
        )

    def test_dspark_context_window_sees_full_context(self):
        from specforge.algorithms.common.dflash_family_model import (
            create_dflash_sdpa_mask,
        )

        model = DeepseekV4DSparkDraftModel(_tiny_config(v41=True))
        self.assertEqual(model.context_window, 8)
        self.assertFalse(model.context_window_includes_query)

        anchors = torch.tensor([[12]])
        keep = torch.ones(1, 1, dtype=torch.bool)
        mask = create_dflash_sdpa_mask(
            anchors,
            keep,
            S=16,
            block_size=2,
            device=anchors.device,
            context_window=model.context_window,
            context_window_includes_query=model.context_window_includes_query,
        )
        # V4/V4.1 DSpark draft attention gives the draft a full window of
        # target-context tokens: positions [12-8, 11] = [4, 11].
        self.assertTrue(bool(mask[0, 0, 0, 4]))
        self.assertFalse(bool(mask[0, 0, 0, 3]))
        self.assertFalse(bool(mask[0, 0, 0, 12]))

    def test_checked_in_v41_config_matches_checkpoint_layout(self):
        repo_root = Path(__file__).resolve().parents[3]
        config = AutoDraftModelConfig.from_file(
            str(repo_root / "configs" / "deepseek-v4.1-flash-dspark.json")
        )
        self.assertEqual(config.hidden_size, 5120)
        self.assertEqual(config.q_lora_rank, 1280)
        self.assertEqual(config.moe_intermediate_size, 2304)
        self.assertEqual(config.rms_norm_eps, 1e-20)
        self.assertEqual(config.n_routed_experts, 384)
        self.assertEqual(config.dspark_n_routed_experts, 128)
        self.assertEqual(config.dspark_num_experts_per_tok, 3)
        self.assertFalse(config.q_head_norm)
        self.assertTrue(config.hc_pre_from_prev_sublayer)
        self.assertTrue(config.dspark_target_attn_input)
        self.assertEqual(config.dflash_config["target_layer_ids"], [37, 38, 39])
        self.assertEqual(config.dflash_config["num_layers"], 3)
        self.assertEqual(config.dflash_config["block_size"], 5)
        self.assertEqual(config.dflash_config["markov_rank"], 256)


if __name__ == "__main__":
    unittest.main(verbosity=2)
