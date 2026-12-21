# DeepSeek-V4.1 Flash DSpark offline training

This branch trains only the three DeepSeek-V4.1 `mtp.*` DSpark layers. The
trainer also loads the frozen target embedding and LM head; it does not build
the 40-layer target decoder. The draft config is
`configs/deepseek-v4.1-flash-dspark.json`.

## Differences from DeepSeek-V4

DeepSeek-V4.1 is not a config-only variant of DeepSeek-V4. The draft path differs
in four places:

- **Target features are attention inputs.** V4.1 captures the mean of the mHC
  streams at the input of target layers `37`, `38`, `39` (after any earlier
  Engram injection). DeepSeek-V4 captured post-layer outputs at `40`, `41`, `42`.
  Existing V4 hidden-state caches are therefore invalid.
- **Single-pass (lagged) mHC.** Each sublayer reads the `pre_mix` produced by
  its predecessor and passes its own `pre_mix` onward. The final draft head
  collapses with the last `pre_mix`; V4.1 checkpoints contain no `hc_head_*`
  tensors.
- **No q-head RMSNorm.** The V4.1 draft attention config sets
  `q_head_norm=false`.
- **Different draft MoE.** V4.1 target layers use 384 routed experts with 6
  active, while the `mtp.*` draft layers use 128 routed experts with 3 active
  (`dspark_n_routed_experts=128`,
  `dspark_num_experts_per_tok=3`). The draft is also wider
  (`hidden_size=5120`, `q_lora_rank=1280`,
  `moe_intermediate_size=2304`, `rms_norm_eps=1e-20`).

## Capture target features

Use a DeepSeek-V4.1-capable SGLang build. Offline capture calls the model's
native `set_dspark_layers_to_capture` hook; the hook selects the correct
attention-input semantics for V4.1. If the loaded model does not expose that
hook, SpecForge raises an error instead of silently falling back to the V4
post-layer hook.

```bash
python -m torch.distributed.run --nproc_per_node=8 \
  scripts/prepare_hidden_states.py \
  --strategy dspark \
  --target-model-path /path/to/DeepSeek-V4.1-Flash-1017 \
  --draft-model-config configs/deepseek-v4.1-flash-dspark.json \
  --data-path /path/to/dsv41-preformatted.jsonl \
  --output-path /path/to/dsv41-hidden-states \
  --is-preformatted \
  --chat-template deepseek-v3 \
  --max-length 32768 \
  --response-only \
  --response-context-tokens 128 \
  --sglang-context-length 32768 \
  --tp-size 8 \
  --batch-size 1
```

`--is-preformatted` expects text produced by the DeepSeek-V4.1 Python encoder
and uses the `deepseek-v3` role markers for the loss mask. This branch does not
ship a full V4.1 conversational encoder/parser; prepare the conversations with
the V4.1 `encoding.py` first.

The target config is parsed by SpecForge's metadata-only V4.1 wrapper, so the
pinned Transformers release does not need to register `deepseek_v41`.

**SGLang version note.** This branch pins `sglang==0.5.14`, and its offline
capture adapter targets that release's runner API. DeepSeek-V4.1 support landed
in newer SGLang builds and also changed parts of the runner/capture API. If the
V4.1-capable SGLang you use cannot initialize `specforge/offline_capture`, port
the capture adapter from the newer branch (`origin/dsv41f` has a version for a
newer SGLang API) or produce the same `specforge_hidden_states_v1` feature files
with an equivalent external capture pipeline. The draft model, loader, loss,
and export paths in this branch are independent of that adapter.

## Train

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
uv run --active --no-sync specforge train \
  --config examples/configs/deepseek-v4.1-flash-dspark-offline-smoke.yaml \
  model.target_model_path=/path/to/DeepSeek-V4.1-Flash-1017 \
  model.draft_checkpoint_path=/path/to/DeepSeek-V4.1-Flash-1017 \
  data.hidden_states_path=/path/to/dsv41-hidden-states
```

The warm start loads only `mtp.*` tensors. It accepts both V4 and V4.1 Markov
head spellings (`markov_head.markov_w1/w2` and `markov_head.embed/head`), while
the V4.1 checkpoint's extra `ffn.gate.bias_vl` is ignored for text-only DSpark.

## Export

Draft-only export:

```bash
specforge export --to hf \
  --checkpoint outputs/dsv41-dspark-response-offline-smoke/dsv41-dspark-response-offline-smoke-latest \
  --draft-config configs/deepseek-v4.1-flash-dspark.json \
  --embedding-source /path/to/DeepSeek-V4.1-Flash-1017 \
  --output-dir ./exports/dsv41-dspark-hf
```

Merge trained `mtp.*` tensors into a full V4.1 serving directory:

```bash
uv run --active --no-sync python scripts/export_deepseek_v4_dspark_checkpoint.py \
  --base-hf-model /path/to/DeepSeek-V4.1-Flash-1017 \
  --checkpoint ./outputs/dsv41-dspark-response-offline-smoke/dsv41-dspark-response-offline-smoke-latest \
  --output-dir ./exports/dsv41-flash-dspark-trained-draft \
  --overwrite
```

Both exporters keep non-draft target weights unchanged and emit the V4.1
`markov_head.embed`/`head` names so the overlay matches the base checkpoint.

## How to check the implementation

1. **Weight-free structural check** (no GPU, no weight load):

   ```bash
   python scripts/check_deepseek_v4_1_dspark_checkpoint.py \
     --model-path /path/to/DeepSeek-V4.1-Flash-1017
   ```

   Expected final line:
   `OK: draft config and checkpoint mtp/* keys are consistent`.
   For the released V4.1 layout it reports 1221 model `mtp.*` keys, all mapped,
   with scale tensors and the three `ffn.gate.bias_vl` tensors ignored.

2. **Unit tests** (mHC equations, initial/final pre-mix, q-head switch, MoE
   override, checkpoint names, offline config wrapper):

   ```bash
   python -m pytest \
     tests/test_modeling/test_draft/test_deepseek_v4_dspark_v41.py \
     tests/test_runtime/test_deepseek_v41_offline_config.py -q
   ```

3. **Feature shape check** after capture: every feature record stores
   `aux_hidden_state` of width `3 * 5120 = 15360` and `hidden_state` of width
   `5120`. A width of `3 * 4096` means the cache came from a V4 model or from
   the old post-layer hook.

4. **One-step smoke**: the YAML points at real target features and a V4.1
   checkpoint; a successful step proves the feature/model/loader path end to
   end. For exact official-inference parity, compare the draft hidden states or
   logits against the released `inference/model.py` `forward_spec` (or DeepInfer)
   using the same weights and positions. The training path keeps RMSNorm, mHC,
   attention sink and router-bias parameters in FP32, as in the existing V4
   DSpark path; some other heads stay in the configured BF16 train dtype. When
   the inference runtime stores norm weights in BF16, compare with a small
   tolerance.
