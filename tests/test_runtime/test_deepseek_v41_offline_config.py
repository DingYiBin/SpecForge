"""Metadata-only DeepSeek-V4.1 target configuration for DSpark."""

import json
from types import SimpleNamespace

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


def test_online_dspark_bundle_uses_metadata_target_config(tmp_path, monkeypatch):
    """Windowed/online DSpark must not require Transformers to know deepseek_v41."""
    from specforge.algorithms.model_providers import AlgorithmModelParts
    from specforge.training import assembly

    (tmp_path / "config.json").write_text(
        json.dumps(_v41_config()), encoding="utf-8"
    )
    draft_config = SimpleNamespace(
        vocab_size=129280,
        draft_vocab_size=129280,
        hidden_size=5120,
    )
    draft_model = SimpleNamespace()
    provider = SimpleNamespace(
        needs_input_tools=lambda cfg, model: False,
        build_training_model=lambda *args: AlgorithmModelParts(
            model=object(),
            capture_layers=[37, 38, 39],
        ),
        resolve_capture_layers=lambda *args: [37, 38, 39],
    )
    step_provider = SimpleNamespace(
        bind_runtime=lambda *args, **kwargs: {}
    )
    algorithm = SimpleNamespace(
        name="dspark",
        providers=SimpleNamespace(model=provider, step=step_provider),
    )
    cfg = SimpleNamespace(
        mode="online",
        model=SimpleNamespace(
            target_model_path=str(tmp_path),
            cache_dir=None,
            trust_remote_code=True,
            draft_model_config="draft.json",
            vocab_mapping_path="",
            embedding_key="embed.weight",
            lm_head_key="head.weight",
            load_target_embedding=True,
            input_modality="text",
            torch_dtype="bfloat16",
        ),
        data=SimpleNamespace(
            hidden_states_path="",
            eval_hidden_states_path="",
        ),
    )
    monkeypatch.setattr(
        assembly,
        "_load_draft",
        lambda cfg, algorithm: (draft_config, draft_model),
    )

    bundle = assembly.build_model_bundle(cfg, algorithm=algorithm)

    assert bundle.target_hidden_size == 5120
    assert bundle.target_vocab_size == 129280
    assert bundle.capture_layers == [37, 38, 39]
