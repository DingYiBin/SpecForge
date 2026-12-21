#!/usr/bin/env bash
# 在训练侧（或采集服务可访问的节点）启动一个供 spec-capture 使用的
# mooncake_master。
#
# 用法：
#   bash tools/scripts/start_mooncake_master.sh [start|stop|status] [host_ip]
#   bash tools/scripts/start_mooncake_master.sh 10.x.x.x
#
# 端口默认沿用 SpecForge managed_local 的 35551/35880/35903，可用环境变量覆盖：
#   MOONCAKE_MASTER_RPC_PORT=35551
#   MOONCAKE_MASTER_METADATA_PORT=35880
#   MOONCAKE_MASTER_METRICS_PORT=35903
#   MOONCAKE_MASTER_LOG_DIR=/tmp/mooncake_master
#   MOONCAKE_MASTER_BIN=/path/to/mooncake_master
#
# 启动方式（外层重定向要求日志目录已经存在）：
#   mkdir -p /tmp/mooncake_master
#   setsid nohup bash tools/scripts/start_mooncake_master.sh [host_ip] \
#       > /tmp/mooncake_master/launcher.log 2>&1 &
#
# 停止：bash tools/scripts/start_mooncake_master.sh stop
# 日志：MOONCAKE_MASTER_LOG_DIR（默认 /tmp/mooncake_master）

set -euo pipefail

RPC_PORT="${MOONCAKE_MASTER_RPC_PORT:-35551}"
METADATA_PORT="${MOONCAKE_MASTER_METADATA_PORT:-35880}"
METRICS_PORT="${MOONCAKE_MASTER_METRICS_PORT:-35903}"
CLIENT_TTL="${MOONCAKE_MASTER_CLIENT_TTL:-30}"
LOG_DIR="${MOONCAKE_MASTER_LOG_DIR:-/tmp/mooncake_master}"
PID_FILE="$LOG_DIR/mooncake_master.pid"
HOST_FILE="$LOG_DIR/mooncake_master.host"
MASTER_BIN="${MOONCAKE_MASTER_BIN:-mooncake_master}"

usage() {
    cat >&2 <<'EOF'
usage: start_mooncake_master.sh [start|stop|status] [host_ip]

  start [host_ip]  启动独立的 mooncake_master（默认动作）
  stop             停止 PID 文件记录的 master
  status           查看 PID、gRPC 端口和 metadata HTTP 健康状态

环境变量：
  MOONCAKE_MASTER_RPC_PORT       默认 35551
  MOONCAKE_MASTER_METADATA_PORT  默认 35880
  MOONCAKE_MASTER_METRICS_PORT   默认 35903
  MOONCAKE_MASTER_CLIENT_TTL     默认 30
  MOONCAKE_MASTER_LOG_DIR        默认 /tmp/mooncake_master
  MOONCAKE_MASTER_BIN            默认从 PATH / 常见目录查找
  MOONCAKE_MASTER_HOST           未传 host_ip 时使用

启动后把脚本打印的 MOONCAKE_MASTER_SERVER_ADDR / MOONCAKE_METADATA_SERVER
填到采集服务的 envs 和 SpecForge 的 deployment.disaggregated 中，协议
保持一致。
EOF
}

ACTION=start
if [[ $# -gt 0 ]]; then
    case "$1" in
        start | stop | status)
            ACTION=$1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            # 兼容 GLM 风格的 "start_mooncake_master.sh <host_ip>"。
            ACTION=start
            ;;
    esac
fi

if [[ $# -gt 1 ]]; then
    usage
    exit 2
fi
HOST_IP="${1:-${MOONCAKE_MASTER_HOST:-}}"

mkdir -p "$LOG_DIR"

detect_host_ip() {
    python3 - <<'PY'
import socket
import subprocess

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    sock.connect(("8.8.8.8", 80))
    print(sock.getsockname()[0])
except OSError:
    try:
        out = subprocess.check_output(
            ["hostname", "-I"], text=True, stderr=subprocess.DEVNULL
        )
        addresses = [item for item in out.split() if item and not item.startswith("127.")]
        if addresses:
            print(addresses[0])
    except (OSError, subprocess.CalledProcessError):
        pass
finally:
    sock.close()
PY
}

# status/stop 未显式给 IP 时，沿用上次启动写入的 IP；避免多网卡机器上
# 重新探测到另一张网卡导致健康检查误判。
if [[ -z "$HOST_IP" && ( "$ACTION" == "stop" || "$ACTION" == "status" )     && -f "$HOST_FILE" ]]; then
    HOST_IP=$(cat "$HOST_FILE")
fi
if [[ -z "$HOST_IP" ]]; then
    HOST_IP=$(detect_host_ip)
fi

find_master_bin() {
    local candidate
    if command -v "$MASTER_BIN" >/dev/null 2>&1; then
        command -v "$MASTER_BIN"
        return 0
    fi
    for candidate in \
        "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/mooncake_master}" \
        "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/mooncake_master}" \
        /usr/local/bin/mooncake_master \
        /usr/bin/mooncake_master; do
        [[ -n "$candidate" && -x "$candidate" ]] || continue
        echo "$candidate"
        return 0
    done
    return 1
}

port_listening() {
    local port="$1"
    python3 - "$HOST_IP" "$port" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
sock = socket.socket()
sock.settimeout(2)
try:
    rc = sock.connect_ex((host, port))
finally:
    sock.close()
sys.exit(0 if rc == 0 else 1)
PY
}

metadata_healthy() {
    python3 - "$HOST_IP" "$METADATA_PORT" <<'PY'
import sys
import urllib.error
import urllib.request

host, port = sys.argv[1], int(sys.argv[2])
# 绕过 curl/urllib 的全局 http_proxy；探测只打本机/推理机地址。
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    opener.open(f"http://{host}:{port}/health", timeout=2).read()
    print("0")
except urllib.error.HTTPError:
    print("0")  # 任何 HTTP 应答都证明 HTTP server 在监听
except Exception:
    print("1")
PY
}

rpc_healthy() {
    if port_listening "$RPC_PORT"; then
        echo 0
    else
        echo 1
    fi
}

print_endpoints() {
    echo "  master   (gRPC): $HOST_IP:$RPC_PORT"
    echo "  metadata (HTTP): http://$HOST_IP:$METADATA_PORT/metadata"
    echo "  metrics         : $HOST_IP:$METRICS_PORT"
    echo "  logs            : $LOG_DIR"
    echo
    echo "Use this in the capture service envs and SpecForge deployment.disaggregated:"
    echo "  MOONCAKE_PROTOCOL: \"tcp\""
    echo "  MOONCAKE_MASTER_SERVER_ADDR: \"$HOST_IP:$RPC_PORT\""
    echo "  MOONCAKE_METADATA_SERVER: \"http://$HOST_IP:$METADATA_PORT/metadata\""
}

if [[ "$ACTION" == "stop" ]]; then
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        pid=$(cat "$PID_FILE")
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 15); do
            if ! kill -0 "$pid" 2>/dev/null; then
                break
            fi
            sleep 1
        done
        if kill -0 "$pid" 2>/dev/null; then
            echo "WARNING: mooncake_master (PID $pid) still alive, sending SIGKILL" >&2
            kill -KILL "$pid" 2>/dev/null || true
        else
            echo "mooncake_master (PID $pid) stopped"
        fi
    else
        echo "mooncake_master is not running (no live PID file)"
    fi
    rm -f "$PID_FILE" "$HOST_FILE"
    if [[ -n "$HOST_IP" ]]; then
        for port in "$RPC_PORT" "$METADATA_PORT"; do
            if port_listening "$port"; then
                echo "WARNING: $HOST_IP:$port is still listening (another master may remain)" >&2
            fi
        done
    fi
    exit 0
fi

if [[ -z "$HOST_IP" ]]; then
    echo "ERROR: failed to detect host IP; pass host_ip or set MOONCAKE_MASTER_HOST" >&2
    exit 1
fi

if [[ "$ACTION" == "status" ]]; then
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "mooncake_master running (PID $(cat "$PID_FILE"))"
        print_endpoints
        rpc=$(rpc_healthy)
        metadata=$(metadata_healthy)
        echo "health: rpc=$([[ "$rpc" == "0" ]] && echo ok || echo down) metadata=$([[ "$metadata" == "0" ]] && echo ok || echo down)"
        if [[ "$rpc" == "0" && "$metadata" == "0" ]]; then
            exit 0
        fi
        exit 1
    fi
    echo "mooncake_master is not running"
    exit 1
fi

# ---- start ----
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "ERROR: mooncake_master already running (PID $(cat "$PID_FILE")); stop it first" >&2
    exit 1
fi
rm -f "$PID_FILE" "$HOST_FILE"

MASTER_BIN=$(find_master_bin) || {
    echo "ERROR: mooncake_master binary not found" >&2
    echo "install the Mooncake wheel or set MOONCAKE_MASTER_BIN=/path/to/mooncake_master" >&2
    exit 1
}

for port in "$RPC_PORT" "$METADATA_PORT"; do
    if port_listening "$port"; then
        echo "ERROR: $HOST_IP:$port is already in use by another process" >&2
        echo "another mooncake_master may be running; inspect: pgrep -af mooncake_master" >&2
        exit 1
    fi
done

echo "Starting mooncake_master on $HOST_IP"
echo "  binary: $MASTER_BIN"
print_endpoints

nohup "$MASTER_BIN" \
    --rpc_address="$HOST_IP" \
    --rpc_port="$RPC_PORT" \
    --enable_http_metadata_server=true \
    --http_metadata_server_host="$HOST_IP" \
    --http_metadata_server_port="$METADATA_PORT" \
    --metrics_port="$METRICS_PORT" \
    --client_ttl="$CLIENT_TTL" \
    --log_dir="$LOG_DIR" \
    >"$LOG_DIR/stdout.log" 2>&1 </dev/null &
MASTER_PID=$!
echo "$MASTER_PID" >"$PID_FILE"

rpc_ok=1
metadata_ok=1
for _ in $(seq 1 30); do
    if ! kill -0 "$MASTER_PID" 2>/dev/null; then
        echo "ERROR: mooncake_master exited early; tail of $LOG_DIR/stdout.log:" >&2
        tail -20 "$LOG_DIR/stdout.log" >&2 || true
        rm -f "$PID_FILE" "$HOST_FILE"
        exit 1
    fi
    rpc_ok=$(rpc_healthy)
    metadata_ok=$(metadata_healthy)
    if [[ "$rpc_ok" == "0" && "$metadata_ok" == "0" ]]; then
        echo "$HOST_IP" >"$HOST_FILE"
        echo "OK: mooncake_master healthy (PID $MASTER_PID)"
        exit 0
    fi
    sleep 1
done

if [[ "$rpc_ok" != "0" ]]; then
    echo "ERROR: gRPC port $HOST_IP:$RPC_PORT did not become ready" >&2
fi
if [[ "$metadata_ok" != "0" ]]; then
    echo "ERROR: metadata HTTP port $HOST_IP:$METADATA_PORT did not become ready" >&2
fi
echo "--- $LOG_DIR/stdout.log head ---" >&2
head -30 "$LOG_DIR/stdout.log" >&2 || true
echo "--- $LOG_DIR/stdout.log tail ---" >&2
tail -20 "$LOG_DIR/stdout.log" >&2 || true
kill -TERM "$MASTER_PID" 2>/dev/null || true
rm -f "$PID_FILE" "$HOST_FILE"
exit 1
