#!/usr/bin/env bash
# DS4.1 DSpark windowed-online smoke launcher for an 8-card / 16-die A3 node.
#
# This is intentionally a SMOKE launch: it runs two optimizer steps with 16 DP,
# which consumes exactly one 32-child parent group. For a production run,
# remove the training.max_steps/total_steps/save_interval overrides, set a stable
# RUN_ID/OUTPUT_DIR, and keep the HCCL environment when moving to another node.
#
# Common overrides (environment variable):
#   MODEL_PATH, TARGET_MODEL_PATH, DRAFT_CHECKPOINT_PATH
#   TRAIN_BIN, CAPTURE_URL, MASTER_ADDR, MASTER_RPC_PORT, MASTER_METADATA_PORT
#   NPROC_PER_NODE, ASCEND_RT_VISIBLE_DEVICES, HCCL_SOCKET_IFNAME
#   OUTPUT_DIR, RUN_ID, SPILL_ROOT, SMOKE_STEPS, SAVE_INTERVAL, MAX_CHECKPOINTS,
#   SPECFORGE_BIN
#   DSPARK_CE_LOSS_ALPHA, DSPARK_L1_LOSS_ALPHA,
#   DSPARK_CONFIDENCE_HEAD_ALPHA, DSPARK_OPD_LOSS_ALPHA
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Work from either tools/scripts/ or a copy placed at the repository root.
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "$REPO_ROOT" ]]; then
    candidate="$SCRIPT_DIR"
    while [[ "$candidate" != "/" && ! -d "$candidate/examples/configs" ]]; do
        candidate="$(dirname -- "$candidate")"
    done
    if [[ -d "$candidate/examples/configs" ]]; then
        REPO_ROOT="$candidate"
    else
        REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
    fi
fi
cd "$REPO_ROOT"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp23s0f3}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-7200}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export FSDP_SHARDING="${FSDP_SHARDING:-FULL_SHARD}"
export MC_FORCE_TCP="${MC_FORCE_TCP:-1}"

MODEL_PATH="${MODEL_PATH:-/model/open-source/DeepSeek-V4.1-Flash-1214}"
TARGET_MODEL_PATH="${TARGET_MODEL_PATH:-$MODEL_PATH}"
DRAFT_CHECKPOINT_PATH="${DRAFT_CHECKPOINT_PATH:-$MODEL_PATH}"
TRAIN_BIN="${TRAIN_BIN:-/share/d00646319/dsv41-windowed/train.bin}"
CAPTURE_URL="${CAPTURE_URL:-http://10.37.150.177:8000}"
MASTER_ADDR="${MASTER_ADDR:-10.37.155.177}"
MASTER_RPC_PORT="${MASTER_RPC_PORT:-35551}"
MASTER_METADATA_PORT="${MASTER_METADATA_PORT:-35880}"
CONFIG="${CONFIG:-examples/configs/deepseek-v4.1-flash-dspark-windowed-online.yaml}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv4.1-flash}"
NPROC_PER_NODE="${NPROC_PER_NODE:-16}"
SPILL_ROOT="${SPILL_ROOT:-/tmp/specforge-spill}"
SPECFORGE_BIN="${SPECFORGE_BIN:-specforge}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}"
RUN_ID="${RUN_ID:-dsv4.1-windowed-smoke-${RUN_STAMP}}"
OUTPUT_DIR="${OUTPUT_DIR:-/share/d00646319/dsv41-windowed/run-smoke-${RUN_STAMP}}"
# SMOKE_STEPS is optimizer steps, not sample count. With 16 DP, batch=1 and
# accumulation=1, each step consumes 16 child windows; with 32 children per
# parent, steps must be even and 2 steps = one parent group. The current
# train.bin has 53,463 parents per epoch (ceil(1,539,712,887 / 28,800)), so a
# full one-epoch run is 106,926 steps at 16 DP. Raise training.num_epochs as
# well if you want to consume more than one epoch.
SMOKE_STEPS="${SMOKE_STEPS:-2}"
SAVE_INTERVAL="${SAVE_INTERVAL:-$SMOKE_STEPS}"
# Keep only the newest N step checkpoints (0 = keep all).
MAX_CHECKPOINTS="${MAX_CHECKPOINTS:-2}"

# The capture features are teacher-forced target prefill states, not target-
# model rollouts. Use pure distribution L1 by default; the checked-in recipe's
# 0.1/0.9 CE/L1 default remains available by exporting these variables.
DSPARK_CE_LOSS_ALPHA="${DSPARK_CE_LOSS_ALPHA:-0.0}"
DSPARK_L1_LOSS_ALPHA="${DSPARK_L1_LOSS_ALPHA:-1.0}"
DSPARK_CONFIDENCE_HEAD_ALPHA="${DSPARK_CONFIDENCE_HEAD_ALPHA:-1.0}"
DSPARK_OPD_LOSS_ALPHA="${DSPARK_OPD_LOSS_ALPHA:-0.0}"

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: config not found: $CONFIG (run from the SpecForge repo)" >&2
    exit 1
fi
if [[ ! -e "$TARGET_MODEL_PATH" ]]; then
    echo "ERROR: target model path not found: $TARGET_MODEL_PATH" >&2
    exit 1
fi
if [[ ! -e "$DRAFT_CHECKPOINT_PATH" ]]; then
    echo "ERROR: draft checkpoint path not found: $DRAFT_CHECKPOINT_PATH" >&2
    exit 1
fi
if [[ ! -f "$TRAIN_BIN" ]]; then
    echo "ERROR: training token bin not found: $TRAIN_BIN" >&2
    exit 1
fi
if ! command -v "$SPECFORGE_BIN" >/dev/null 2>&1; then
    echo "ERROR: cannot execute '$SPECFORGE_BIN'; activate the SpecForge environment" >&2
    exit 1
fi
if command -v ip >/dev/null 2>&1 && ! ip link show "$HCCL_SOCKET_IFNAME" >/dev/null 2>&1; then
    echo "ERROR: network interface '$HCCL_SOCKET_IFNAME' was not found." >&2
    echo "Set HCCL_SOCKET_IFNAME to the training NIC (check 'ip -br addr')." >&2
    exit 1
fi

cat <<EOF
DS4.1 DSpark windowed smoke
  config              : $CONFIG
  target model        : $TARGET_MODEL_PATH
  draft checkpoint    : $DRAFT_CHECKPOINT_PATH
  token bin           : $TRAIN_BIN
  capture server      : $CAPTURE_URL
  mooncake master     : $MASTER_ADDR:$MASTER_RPC_PORT
  mooncake metadata   : http://$MASTER_ADDR:$MASTER_METADATA_PORT/metadata
  visible devices     : $ASCEND_RT_VISIBLE_DEVICES
  HCCL/GLOO interface : $HCCL_SOCKET_IFNAME
  DP processes        : $NPROC_PER_NODE
  smoke optimizer steps: $SMOKE_STEPS
  save interval       : $SAVE_INTERVAL
  max checkpoints     : $MAX_CHECKPOINTS
  loss (CE/L1/conf/OPD): $DSPARK_CE_LOSS_ALPHA / $DSPARK_L1_LOSS_ALPHA / $DSPARK_CONFIDENCE_HEAD_ALPHA / $DSPARK_OPD_LOSS_ALPHA
  run id              : $RUN_ID
  output dir          : $OUTPUT_DIR
EOF

CMD=(
    "$SPECFORGE_BIN"
    train
    --config "$CONFIG"
    "model.target_model_path=$TARGET_MODEL_PATH"
    "model.draft_checkpoint_path=$DRAFT_CHECKPOINT_PATH"
    "model.served_model_name=$SERVED_MODEL_NAME"
    "data.parent_bin_path=$TRAIN_BIN"
    "deployment.trainer.nproc_per_node=$NPROC_PER_NODE"
    "deployment.disaggregated.server_urls=[\"$CAPTURE_URL\"]"
    "deployment.disaggregated.mooncake_master_server_addr=$MASTER_ADDR:$MASTER_RPC_PORT"
    "deployment.disaggregated.mooncake_metadata_server=http://$MASTER_ADDR:$MASTER_METADATA_PORT/metadata"
    "deployment.disaggregated.spill_root=$SPILL_ROOT"
    "run_id=$RUN_ID"
    "output_dir=$OUTPUT_DIR"
    "deployment.disaggregated.control_dir=$OUTPUT_DIR/control"
    "deployment.disaggregated.consumer_state_dir=$OUTPUT_DIR/consumer-state"
    "training.dspark_ce_loss_alpha=$DSPARK_CE_LOSS_ALPHA"
    "training.dspark_l1_loss_alpha=$DSPARK_L1_LOSS_ALPHA"
    "training.dspark_confidence_head_alpha=$DSPARK_CONFIDENCE_HEAD_ALPHA"
    "training.dspark_opd_loss_alpha=$DSPARK_OPD_LOSS_ALPHA"
    "training.max_steps=$SMOKE_STEPS"
    "training.total_steps=$SMOKE_STEPS"
    "training.save_interval=$SAVE_INTERVAL"
    "training.max_checkpoints=$MAX_CHECKPOINTS"
    "training.log_interval=1"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
