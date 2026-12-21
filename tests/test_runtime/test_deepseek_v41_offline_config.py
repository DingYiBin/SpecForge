"""Metadata-only DeepSeek-V4.1 target configuration for offline DSpark."""

import json

import pytest

from specforge.modeling.draft.deepseek_v4_dspark import (
    resolve_dspark_target_attn_input,
)
from specforge.modeling.target.offline_config import load_offline_target_config


def _v41_config():
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": 5120,
            "vocab_size": 129280,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-20,
            "sliding_window": 128,
            "tie_word_embeddings": False,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536,
            },
        },
    }


def test_loads_multimodal_v41_wrapper(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(_v41_config()), encoding="utf-8"
    )

    config = load_offline_target_config(tmp_path)

    assert type(config).__name__ == "DeepseekV41OfflineConfig"
    assert config.model_type == "deepseek_v41"
    assert config.hidden_size == 5120
    assert config.vocab_size == 129280
    assert config.num_hidden_layers == 40
    assert config.tie_word_embeddings is False
    assert config.text_config.model_type == "deepseek_v41_text"
    assert config.text_config.hidden_size == 5120
    assert config.text_config.pad_token_id == 2
    assert resolve_dspark_target_attn_input(config) is True
    # The wrapper must not fall back to AutoConfig's unknown-model error.
    assert (tmp_path / "config.json").exists()


def test_loads_bare_v41_text_config(tmp_path):
    payload = _v41_config()["text_config"]
    (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")

    config = load_offline_target_config(tmp_path)

    assert config.model_type == "deepseek_v41"
    assert config.text_config.model_type == "deepseek_v41_text"
    assert config.hidden_size == 5120
    assert config.pad_token_id == 0
    assert resolve_dspark_target_attn_input(config) is True


@pytest.mark.parametrize("key", ("hidden_size", "vocab_size", "num_hidden_layers"))
def test_rejects_incomplete_text_config(tmp_path, key):
    payload = _v41_config()
    payload["text_config"].pop(key)
    (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=key):
        load_offline_target_config(tmp_path)
