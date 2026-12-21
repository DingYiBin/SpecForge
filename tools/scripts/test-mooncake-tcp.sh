#!/usr/bin/env bash
# TCP 模式 mooncake put/get 端到端验证（不需要 NPU / torch_npu）。
#
# 用途：绕开 ascend/RoCE 握手问题，单独验证 master + metadata + key 寻址 +
# 数据通路这条完整链路。
#
# 用法（两端都必须设 MC_FORCE_TCP，transport 必须匹配）：
#   P 节点:  bash test-mooncake-tcp.sh <master IP> put
#   C 节点:  bash test-mooncake-tcp.sh <master IP> get
# master IP 是第 1 个参数，必填（无默认值），也可用 MOONCAKE_MASTER_IP
# 环境变量传入。本机 IP 默认自动探测——取"到 master 的路由源地址"（UDP
# connect 只做路由决策不发包，多网卡机器也能选对 NIC），可用第 3 个
# 参数或 MOONCAKE_LOCAL_IP 显式覆盖：
#   bash test-mooncake-tcp.sh <master IP> get <本机IP>
# 端口默认 35880/35551（与仓库内 start_mooncake_master.sh 一致），可用
# MOONCAKE_MASTER_METADATA_PORT / MOONCAKE_MASTER_RPC_PORT 覆盖：
#   MOONCAKE_MASTER_METADATA_PORT=28080 bash test-mooncake-tcp.sh <master IP> get
#
# put 侧写完后保活 300s，期间到 C 侧跑 get。
set -euo pipefail

MASTER_IP="${1:-${MOONCAKE_MASTER_IP:-}}"
if [ -z "$MASTER_IP" ]; then
    echo "用法: $0 <master IP> put|get [本机IP]" >&2
    echo "ERROR: 请传 master IP（第 1 个参数）或 export MOONCAKE_MASTER_IP" >&2
    exit 1
fi
ROLE="${2:?用法: $0 <master IP> put|get [本机IP]}"
if [ "$ROLE" != "put" ] && [ "$ROLE" != "get" ]; then
    echo "ERROR: 第 2 个参数必须是 put 或 get，收到: $ROLE" >&2
    exit 1
fi
LOCAL_IP="${3:-${MOONCAKE_LOCAL_IP:-}}"

# NPU 版 wheel 编译期无条件安装 ascend transport（无 ACL context 时必败）；
# MC_FORCE_TCP 是引擎层开关（transfer_engine_impl.cpp）：跳过所有硬件
# transport，纯 TCP。两端都要设，否则 transport 不匹配。
export MC_FORCE_TCP=1

METADATA_PORT="${MOONCAKE_MASTER_METADATA_PORT:-35880}"
RPC_PORT="${MOONCAKE_MASTER_RPC_PORT:-35551}"
METADATA_SERVER="http://${MASTER_IP}:${METADATA_PORT}/metadata"
MASTER_ADDR="${MASTER_IP}:${RPC_PORT}"
# 用新 key，避免残留 lease/半写状态的旧对象
KEY="dspark-curl/test-tcp:g0/x"

# ---- 本机 IP 自动探测（未显式指定时）----
# 依次尝试：到 master 的路由源地址 → 到 8.8.8.8 的源地址 → hostname -I。
# UDP connect 不发包、不要求 master 可达，只让内核做路由决策选源地址。
if [ -z "$LOCAL_IP" ]; then
    if ! LOCAL_IP=$(python3 - "$MASTER_IP" "$RPC_PORT" <<'EOF'
import socket, subprocess, sys
ip, port = sys.argv[1], int(sys.argv[2])
for target in ((ip, port), ("8.8.8.8", 80)):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(target)
        local = s.getsockname()[0]
        s.close()
        if local and not local.startswith("127."):
            print(local)
            sys.exit(0)
    except OSError:
        pass
try:
    out = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    if out:
        print(out[0])
        sys.exit(0)
except Exception:
    pass
print("ERROR: 本机 IP 探测失败，请显式传入（第 2 个参数或 MOONCAKE_LOCAL_IP）", file=sys.stderr)
sys.exit(1)
EOF
); then
        exit 1
    fi
    echo "[info] 本机 IP 自动探测（到 master $MASTER_IP 的路由源地址）: $LOCAL_IP"
fi

# ---- 预检：master 必须先可达，否则引擎会在 setup 里重试 20 次刷屏 ----
# metadata 用真 HTTP 请求（绕过 http_proxy；任何 HTTP 应答都算活），
# gRPC 端口用 TCP 探测。失败时 1 行报错退出，指向 master 侧排查。
python3 - "$MASTER_IP" "$METADATA_PORT" "$RPC_PORT" <<'EOF'
import socket, sys, urllib.request, urllib.error

ip, mport, rport = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

s = socket.socket(); s.settimeout(2)
rc = s.connect_ex((ip, rport)); s.close()
if rc != 0:
    print(f"ERROR: master gRPC 端口 {ip}:{rport} 不通（rc={rc}）——"
          f"master 未启动或已退出，先在 master 机器上检查进程/端口/日志", file=sys.stderr)
    sys.exit(1)

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    opener.open(f"http://{ip}:{mport}/health", timeout=2).read()
except urllib.error.HTTPError:
    pass  # 有 HTTP 应答（404/400 等）也证明服务在正常处理请求
except Exception as e:
    print(f"ERROR: master metadata 端口 {ip}:{mport} 无 HTTP 应答（{e}）——"
          f"HTTP metadata 服务可能已挂（进程在但端口不监听），"
          f"在 master 机器上: ps -ef | grep mooncake_master; tail /tmp/mooncake_master/stdout.log", file=sys.stderr)
    sys.exit(1)
print(f"[preflight] master 可达: {ip}:{rport}(gRPC) + http://{ip}:{mport}/health", flush=True)
EOF

python3 - "$ROLE" "$LOCAL_IP" "$METADATA_SERVER" "$MASTER_ADDR" "$KEY" <<'EOF'
import sys
import time
import torch

role, local_ip, metadata_server, master_addr, key = sys.argv[1:6]

from mooncake.store import MooncakeDistributedStore, ReplicateConfig

store = MooncakeDistributedStore()
rc = store.setup(
    local_hostname=local_ip,
    metadata_server=metadata_server,
    global_segment_size=1073741824,
    local_buffer_size=1073741824,
    protocol="tcp",
    rdma_devices="",
    master_server_addr=master_addr,
)
print(f"[{role}] setup rc = {rc}", flush=True)
if rc is not None and int(rc) != 0:
    sys.exit(1)

if role == "put":
    t = torch.arange(1024, dtype=torch.bfloat16)
    nb = t.numel() * t.element_size()
    try:
        store.register_buffer(t.data_ptr(), nb)
    except Exception:
        pass  # 部分 build 自动注册
    cfg = ReplicateConfig()
    cfg.replica_num = 1
    cfg.with_hard_pin = True
    rc2 = store.put_from(key, t.data_ptr(), nb, cfg)
    print(f"[put] put rc = {rc2}", flush=True)
    if rc2 is not None and int(rc2) < 0:
        sys.exit(1)
    print("[put] 对象已写入，保活 300s —— 现在去 C 侧跑 get", flush=True)
    time.sleep(300)
else:
    buf = torch.zeros(1024, dtype=torch.bfloat16)
    nb = buf.numel() * buf.element_size()
    try:
        store.register_buffer(buf.data_ptr(), nb)
    except Exception:
        pass
    rc2 = store.get_into(key, buf.data_ptr(), nb)
    print(f"[get] get rc = {rc2}", flush=True)
    ok = torch.equal(buf, torch.arange(1024, dtype=torch.bfloat16))
    print("[get] 数据一致:", ok, flush=True)
    sys.exit(0 if (rc2 == 0 and ok) else 1)
EOF
