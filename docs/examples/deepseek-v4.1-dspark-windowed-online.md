# DeepSeek-V4.1 Flash DSpark windowed online training

This recipe trains only the three DeepSeek-V4.1 `mtp.*` DSpark layers from a
streaming int32 token ring. One long parent prompt is captured by an external
vLLM-xyserve server and fanned out by the SpecForge producer into overlapping
1024-token child windows. The checked-in recipe uses 32 children with overlap
128:

```text
parent_length = 1024 + (32 - 1) * (1024 - 128) = 28800 tokens
             = 128 + 32 * 896
```

The draft config is `configs/deepseek-v4.1-flash-dspark.json`. The complete
recipe is `examples/configs/deepseek-v4.1-flash-dspark-windowed-online.yaml`.

## Inference-side prerequisite (vLLM-xyserve)

Use a DeepSeek-V4.1-capable vLLM-xyserve build and enable its spec-capture
path (`VLLM_XYSERVE_ENABLE_SPEC_CAPTURE=1`). The capture deployment must:

- disable chunked prefill, prefix caching, and V4.1 bounded replay;
- not attach a KV connector;
- set `max-model-len` and `max-num-batched-tokens` to at least 28801 (the
existing 32769-context capture deployment is sufficient for 28800-token
parents; use 43137 only if you switch to 48 children);
- set `V41_AUX_CAPTURE_BF16=1` (recommended for the long parent);
- use the same Mooncake master/metadata/protocol as SpecForge;
- expose the OpenAI model name configured as `model.served_model_name`;
- when using the vLLM-xyserve deploy proxy, raise
  `VLLM_XYSERVE_PROXY_FORWARD_TIMEOUT_S` (the example uses 900 seconds) so the
  long non-streaming prefill is not cut off at the 300-second default.

The matching vllm-xyserve example is
`examples/configs/deepseek-v4.1-flash_w4a8_mix_windowed_capture.yaml` in the
vllm-xyserve repository. It sets `max-num-seqs: 1` because the windowed
producer keeps one parent capture in flight by default.

The request protocol is vLLM-xyserve-native: SpecForge sends one
`/v1/completions` request per parent with
`vllm_xargs.spec_capture` and polls the Mooncake status object written by the
server. It does not use the SGLang `/generate` + `meta_info["spec_capture"]`
transport.

### QuaRot / w4a8 checkpoints

A QuaRot-exported DeepSeek-V4.1 checkpoint (for example the `w4a8` build)
rotates the backbone hidden basis and folds the target final RMSNorm into
`head.weight`, so that `norm.weight` is all ones and `head.weight` is
`head_orig * norm_orig @ R`. The DSpark draft blocks stay in the **original**
(unrotated, un-folded) basis; the exporter therefore also writes the draft's
own pre-rotation copies under `mtp.0.embed.weight` and
`mtp.<last>.head.weight` (for the three-stage V4.1 draft:
`mtp.2.head.weight`).

SpecForge automatically detects those keys and uses the draft-owned embed/head
for the draft's noise embeddings and base logits. The target `head.weight`
(rotated and norm-folded) is still used for the teacher distribution, because
target `target_last_hidden_states` are captured in the rotated basis. Do **not**
rescale `mtp.2.norm.weight` for a QuaRot checkpoint; that would break the draft
basis instead of fixing it. Check a checkpoint pair with
`tools/scripts/verify_dsv41_head_norm_fold.py --original-dir <orig> --converted-dir <quant>`,
which reports both the fold+rotation relation and the draft leaves.

## Build the token bin

`data.parent_bin_path` must be a flat little-endian int32 token ring. The
checked-in helper samples train and validation conversations from the local
open-perfectblend parquet files and the train_3.5M_CN JSONL file, normalizes
ShareGPT roles (`human`/`gpt`/`assistant`) to DS4.1 roles, applies the official
DeepSeek-V4.1 chat template, shuffles whole conversations, and concatenates
them into `train.bin` and `val.bin`:

```bash
python scripts/prepare_dsv41_chat_bin.py \
  --model-path /path/to/DeepSeek-V4.1-Flash-1017 \
  --open-perfectblend-path /mnt/d/datasets/open-perfectblend \
  --cn-path /mnt/d/datasets/train_3.5M_CN/train_3.5M_CN.json \
  --output-dir /mnt/d/datasets/dsv41-windowed \
  --validation-ratio 0.02 \
  --seed 42
```

The helper writes:

- `train.bin` / `val.bin`: flat `<i4` token streams, directly usable as
  `data.parent_bin_path`;
- `train.idx` / `val.idx`: optional `<i8` per-conversation offsets (disable
  with `--no-write-index`);
- `metadata.json`: source row counts, split sizes, token totals, seed, and the
  template mode.

Because the source datasets have no `reasoning_content`, the default template
mode is `thinking_mode=chat`. Use `--thinking-mode thinking` to exercise the
DS4.1 thinking-mode rendering. By default train uses every row remaining after
the validation split, so the mixture follows the source dataset sizes; pass
`--train-samples-per-dataset` to cap or balance the two sources.

`--train-samples-per-dataset` and `--val-samples-per-dataset` each accept one
or two integers:

- one value: the same count for both datasets;
- two values: first for open-perfectblend, second for train_3.5M_CN.

For example, to take 10000 train / 500 validation rows from each dataset, add
`--train-samples-per-dataset 10000 --val-samples-per-dataset 500`. To take
10000 open-perfectblend rows and 20000 train_3.5M_CN rows, add
`--train-samples-per-dataset 10000 20000 --val-samples-per-dataset 500 1000`.

The train value `0` or an omitted flag means all remaining rows; validation
`0` means no validation split.

## Start the training-side Mooncake master

A standalone launcher is vendored as `tools/scripts/start_mooncake_master.sh`
(copied from the vllm-xyserve repository). Run it on the training/producer
node, or on any host reachable by both SpecForge and the capture server:

```bash
export MOONCAKE_MASTER_BIN=/path/to/mooncake_master  # if it is not on PATH
bash tools/scripts/start_mooncake_master.sh <master-ip>

# status / stop
bash tools/scripts/start_mooncake_master.sh status
bash tools/scripts/start_mooncake_master.sh stop
```

The script prints the gRPC and metadata endpoints. Use the same values on both
sides:

```yaml
# SpecForge recipe
deployment:
  disaggregated:
    mooncake_master_server_addr: "<master-ip>:35551"
    mooncake_metadata_server: "http://<master-ip>:35880/metadata"
    mooncake_protocol: "tcp"

# vllm-xyserve capture envs
envs:
  MOONCAKE_PROTOCOL: "tcp"
  MOONCAKE_MASTER_SERVER_ADDR: "<master-ip>:35551"
  MOONCAKE_METADATA_SERVER: "http://<master-ip>:35880/metadata"
```

Do not also enable `components.mooncake-master` in the vllm-xyserve deployment.
The vllm-xyserve Ascend stack pins `mooncake-transfer-engine-npu` to
`0.3.14.post1+bundled`; use the matching wheel for the master, trainer, and
capture clients. The wheel does not bundle `libibverbs`/`libnl3`; install those
OS packages on the master host if needed (`yum install libibverbs libnl3`).

## Run

Start vLLM-xyserve and Mooncake first. The checked-in recipe targets an
8-card/16-die A3 node (16 DP, `nproc_per_node: 16`):

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_SOCKET_IFNAME=<training-nic>  # e.g. enp23s0f3; verify with ip -br addr
export GLOO_SOCKET_IFNAME=<training-nic>
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

uv run --active --no-sync specforge train \
  --config examples/configs/deepseek-v4.1-flash-dspark-windowed-online.yaml \
  model.target_model_path=/path/to/DeepSeek-V4.1-Flash-1017 \
  model.draft_checkpoint_path=/path/to/DeepSeek-V4.1-Flash-1017 \
  model.served_model_name=dsv4.1-flash \
  data.parent_bin_path=/path/to/dsv41-windowed/train.bin \
  deployment.disaggregated.server_urls='["http://<capture-server>:8000"]' \
  deployment.disaggregated.mooncake_master_server_addr=<master>:35551 \
  deployment.disaggregated.mooncake_metadata_server=http://<master>:35880/metadata
```

On an 8-GPU node, override `deployment.trainer.nproc_per_node=8` and use the
matching `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`; DP is always
`nnodes * nproc_per_node`.

A checked-in smoke launcher is available at
`tools/scripts/run_dsv41_windowed_smoke.sh`. It sets the 16-die A3 visibility and
HCCL interface, points at the local DS4.1 checkpoint and token bin, and runs two
optimizer steps (16 DP x 2 steps = one 32-child parent group). The smoke
launcher defaults to pure target-distribution L1 (CE 0.0, L1 1.0, confidence
1.0, OPD 0.0) because the capture features are teacher-forced target prefill
states rather than target-model rollouts. Override the `DSPARK_*` variables at
the top of the script to compare with the recipe's 0.1/0.9 CE/L1 default.
`SMOKE_STEPS` is optimizer steps, not sample count: with 16 DP and 32 children
per parent, two steps consume one parent group and steps must be even. The
current `train.bin` contains 53,463 parents per epoch, so one full epoch is
106,926 steps at 16 DP; raise `training.num_epochs` too for multiple epochs.
`SAVE_INTERVAL` defaults to `SMOKE_STEPS` and can be set independently (for
example `SAVE_INTERVAL=960`) so a long run keeps periodic checkpoints. Override
the other variables listed at the top of the script for other hosts; for a
production launch, set stable `RUN_ID`/`OUTPUT_DIR` and separate step/save
settings.

On Ascend, keep `HCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` on the same
reachable training NIC for every rank. The first HCCL collective happens while
building the model bundle; if the log reports unconnected ranks such as
`[2, 11]`, check those ranks' earlier logs for a crash, then raise
`HCCL_CONNECT_TIMEOUT`/`HCCL_EXEC_TIMEOUT` and remove `docker0`/`lo` from the
interface choice.

`deployment.disaggregated.spill_root` must be shared by the producer and every
trainer rank. With one node, a node-local `/tmp` tmpfs is the intended path.
Children are written as `{spill_root}/{run_id}/{sample_id}.ckpt` and mmapped by
the trainer ranks; Mooncake carries only the parent.

The producer writes `input_ids`, `loss_mask`, and the vLLM-xyserve target
features (`hidden_states` = V4.1 attention-input mHC mean, and
`target_last_hidden_states`) into one sample generation before adopting the
parent ref. The windowed fan-out then writes independent spill-file children.

## Verify

Weight-free draft/key check:

```bash
python scripts/check_deepseek_v4_1_dspark_checkpoint.py \
  --model-path /path/to/DeepSeek-V4.1-Flash-1017
```

Capture roundtrip (the vllm-xyserve verification script is vendored as
`tools/scripts/test_spec_capture.py`):

```bash
python tools/scripts/test_spec_capture.py \
  --url http://<capture-server>:8000 \
  --model dsv4.1-flash \
  --protocol tcp \
  --master <master-ip>:35551 \
  --metadata http://<master-ip>:35880/metadata \
  --num-tokens 1024 \
  --cleanup
```

This sends a request through the capture server, waits for the Mooncake status
object, and compares the fetched `token_ids` element-wise with the sent prompt.
Use `--token-ids-file` with real tokens from `train.bin` when checking an exact
parent. `--num-tokens 1024` is the quick transport/status check. To validate the
real 28800-token parent, the same capture server that reports a 32769 maximum
context is sufficient; use `--num-tokens 28800`. Increase the capture context to
43137 only if you deliberately use the 48-child geometry.

For a pure Mooncake master/transport check without a capture server, use the
vendored `tools/scripts/test-mooncake-tcp.sh` in two terminals; the `put` side
holds the object for 300 seconds:

```bash
# terminal A
bash tools/scripts/test-mooncake-tcp.sh <master-ip> put

# terminal B, within 300 seconds
bash tools/scripts/test-mooncake-tcp.sh <master-ip> get
```

Transport/windowed unit tests:

```bash
python -m pytest \
  tests/test_runtime/test_xyserve_capture.py \
  tests/test_runtime/test_windowed_capture.py -q
```

A 28.8k-token parent must fit in one prefill on the capture server. If the
first request fails with a status error mentioning chunked prefill, prefix
cache, or bounded replay, re-check the vLLM-xyserve capture deployment flags;
SpecForge rejects a captured sequence whose length differs from the parent.
## Separate draft shards for weight replacement

Some quantized exports (for example the `w4a8` build) scatter the `mtp.*`
draft tensors across many `quant_model_weights-*.safetensors` shards mixed
with target layers, and name the index
`quant_model_weights.safetensors.index.json`. To make the draft replaceable,
repack the original export once:

```bash
python tools/scripts/repack_dsv41_draft_weights.py \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-wo_b_w8 \
  --output-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split
```

The output directory has the trainable draft weights in one
`mtp.safetensors` file: the 1221 `mtp.*` keys a SpecForge checkpoint produces
(the base's `mtp.0.embed.weight`, `mtp.2.head.weight`, and three
`ffn.gate.bias_vl` keys are not trained and stay with the base shards). Target
shards that mixed in trainable `mtp.*` keys are rewritten without those keys,
and both `model.safetensors.index.json` and
`quant_model_weights.safetensors.index.json` are updated. Untouched shards are
hardlinked (or symlinked across filesystems) by default; pass
`--link-mode copy` for a self-contained directory.

To put literally every `mtp.*` key (all 1226) in the single file instead, pass
`--mtp-file-mode all`; the replacement file must then also carry the five
base-only keys and bias_vl entries. To split the file instead of using one
large file (it holds all trainable draft tensors), pass a nonzero
`--max-mtp-shard-size`, e.g. `--max-mtp-shard-size 4GB`.

After training, write the checkpoint's draft tensors into those dedicated
shards while carrying the base model forward:

```bash
python tools/scripts/repack_dsv41_draft_weights.py \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split \
  --output-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-trained \
  --trained-checkpoint /share/.../run-smoke-.../dsv4.1-windowed-smoke-...-latest
```

The script flattens the training `expert_groups.<g>.experts.<e>` keys and maps
`markov_head.markov_w1/w2` to the base checkpoint's spelling. Draft leaves that
the training checkpoint does not own (`mtp.0.embed.weight`,
`mtp.2.head.weight`) stay from the base export. Since the output model's index
already points the trainable keys at `mtp.safetensors`, replacing the draft
later is just copying that one file, for example:

```bash
python tools/scripts/repack_dsv41_draft_weights.py \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split \
  --output-dir /tmp/dsv41-draft-export \
  --trained-checkpoint /path/to/new/training_state.pt
cp /tmp/dsv41-draft-export/mtp.safetensors \
   /path/to/DeepSeek-V4.1-Flash-1214-w4a8-split/mtp.safetensors
```
