"""Metadata-only target configuration for offline DSpark distillation.

No target modeling code is required: the training process loads only frozen
embedding/head tensors, never the target backbone. Qwen4-Exp and
DeepSeek-V4.1 both ship nested/multimodal target configs that the pinned
Transformers release may not register.
"""
from transformers import AutoConfig, PretrainedConfig


class Qwen4ExpOfflineConfig(PretrainedConfig):
    model_type = "qwen4_exp"

    def __init__(self, text_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = PretrainedConfig(**(text_config or {}))


class DeepseekV41OfflineConfig(PretrainedConfig):
    """Metadata-only DeepSeek-V4.1 wrapper (text config + vision fields).

    The pinned Transformers release may not register ``deepseek_v41``. Offline
    DSpark training only needs the target dimensions and the frozen embedding /
    LM-head sizes, so preserve the nested ``text_config`` without constructing
    a target model.
    """

    model_type = "deepseek_v41"

    def __init__(self, text_config=None, **kwargs):
        # A bare text config promoted to the wrapper carries rope fields at
        # top level; they are not needed for offline training.
        kwargs.pop("rope_scaling", None)
        kwargs.pop("rope_parameters", None)
        super().__init__(**kwargs)
        if isinstance(text_config, PretrainedConfig):
            text = text_config.to_dict()
        else:
            text = dict(text_config or {})
        for key in (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "tie_word_embeddings",
        ):
            if key not in text and key in kwargs:
                text[key] = kwargs[key]
        text.setdefault("model_type", "deepseek_v41_text")
        # Offline training reads only dimensions/token ids from the target
        # config. RoPE standardization on a bare PretrainedConfig needs the
        # full generation config, so keep those fields out.
        text.pop("rope_scaling", None)
        text.pop("rope_parameters", None)
        self.text_config = PretrainedConfig(**text)
        # Mirror the fields consumed directly by target-head and capture code.
        for field in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
            "rms_norm_eps",
            "sliding_window",
            "tie_word_embeddings",
        ):
            if field in text:
                setattr(self, field, text[field])


def load_offline_target_config(path, **kwargs):
    payload, _ = PretrainedConfig.get_config_dict(path, **kwargs)
    model_type = payload.get("model_type")
    if model_type in ("deepseek_v41", "deepseek_v41_text"):
        if model_type == "deepseek_v41_text":
            payload = {
                **payload,
                "model_type": "deepseek_v41",
                "text_config": payload,
            }
        text = payload.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("deepseek_v41 requires a nested text_config")
        for key in ("hidden_size", "vocab_size", "num_hidden_layers"):
            if type(text.get(key)) is not int or text[key] <= 0:
                raise ValueError(f"Invalid deepseek_v41 text_config.{key}")
        payload.setdefault(
            "tie_word_embeddings", text.get("tie_word_embeddings", False)
        )
        for key, default in (
            ("bos_token_id", 0),
            ("eos_token_id", 1),
            ("pad_token_id", 0),
        ):
            payload.setdefault(key, text.get(key, default))
        return DeepseekV41OfflineConfig.from_dict(payload)
    if model_type != "qwen4_exp":
        return AutoConfig.from_pretrained(path, **kwargs)
    if not isinstance(payload.get("text_config"), dict):
        raise ValueError("qwen4_exp requires a nested text_config")
    text = payload['text_config']
    for key in ('hidden_size', 'vocab_size', 'num_hidden_layers', 'hc_count'):
        if type(text.get(key)) is not int or text[key] <= 0:
            raise ValueError(f"Invalid qwen4_exp text_config.{key}")
    if payload.get('quantization_config') or text.get('quantization_config'):
        raise ValueError('Qwen3.8 offline training requires the unquantized BF16 checkpoint')
    # Read the frozen head tying convention from the checkpoint, not the
    # generic PretrainedConfig default (which is True).
    payload.setdefault('tie_word_embeddings', text.get('tie_word_embeddings', False))
    return Qwen4ExpOfflineConfig.from_dict(payload)
