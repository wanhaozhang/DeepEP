#!/usr/bin/env bash
set -euo pipefail
DRIVER=$(cd "$(dirname "$0")/../../../.." && pwd)
case "$1" in
  kernel) extra=(--kernel-benchmark device) ;;
  event) extra=() ;;
  *) exit 2 ;;
esac
root=$JOB
master=$MASTER_ADDR
port=$MASTER_PORT
idx=$INDEX
[[ "$idx" =~ ^[0-3]$ && "$port" != "$SHMEM_PORT" ]]
[[ -n "$HCCL_IF_IP" && -n "$GLOO_SOCKET_IFNAME" && -d "$PKG/deep_ep" ]]
[[ "$root" = /* && "$ROUTE" = /* && "$PKG" = /* ]]
# The driver prepends its own source root. Stage tests only so the wheel wins.
src="$DRIVER/experiments/megamoe/tests"
DRIVER="$root/driver-$idx"
mkdir -p "$root"
mkdir "$DRIVER"
mkdir -p "$DRIVER/experiments/megamoe"
cp -R "$src" "$DRIVER/experiments/megamoe/tests"
echo "2c3b404b4b43340e4e7eb3d545719af495f82864ee0ad52cc3136373202c91bc  $DRIVER/experiments/megamoe/tests/w8a8/run_flexbal_training.py" | sha256sum -c -
echo "6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8  $ROUTE" | sha256sum -c -
unset DEEPEP_MEGAMOE_LAUNCH_BARRIER HCCL_SOCKET_IFNAME TORCH_DEVICE_BACKEND_AUTOLOAD DEEPEP_DIAG_SHMEM_PORT_WEIGHTED_QP
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=1500 SHMEM_UDMA_CONNECT_TIMEOUT_MS=1500000
export DEEPEP_MEGAMOE_W8A8_UDMA_TUNING=1 DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE=1 DEEPEP_MEGAMOE_FLEXBAL_PIPELINE=auto
export DEEPEP_SHMEM_ENDPOINT="tcp://$master:$SHMEM_PORT"
export PYTHONPATH="$PKG:$DRIVER:${PYTHONPATH:-}" SHMEM_ROOT="$PKG/deep_ep"
export LD_LIBRARY_PATH="$PKG/deep_ep_experimental/megamoe:$PKG/deep_ep/.libs:$PKG/deep_ep:${LD_LIBRARY_PATH:-}"
export TORCH_EXTENSIONS_DIR="$root/jit-$INDEX"
mkdir -p "$TORCH_EXTENSIONS_DIR"
cd "$root"
cmd=(python -B -m torch.distributed.run --max-restarts=0 --master-addr="$master" --master-port="$port" --nnodes=4 --node-rank="$idx" --nproc-per-node=8
 "$DRIVER"/experiments/megamoe/tests/w8a8/run_flexbal_training.py --output "$root/result" --seq 4096 --hidden 3584 --ffn 1792 --topk 8 --expert-per-rank 8 --seed 20260825
 --routing-mode imbalanced --routes "$ROUTE" --weight-quant 2d --weight-grad-dtype fp32 --weight-grad-out
 --flexbal --flexbal-proportional --flexbal-planner device --fuse-shared-and-redispatch
 --shared-expert fused --shared-backward fused --shared-precision mxfp8
 --save-gmm1-output bf16 --shared-gmm1-save-type bf16 --no-save-dispatched-x
 --topk-weight-dtype bf16 --swiglu-limit 10 --max-recv-tokens 36864
 --forward-dispatch udma --forward-combine udma --backward-redispatch udma --backward-dispatch udma --backward-combine udma
 --warmup 5 --loops 30 --microbatches 0 --compare-fixed-dw --m1-evidence "${extra[@]}")
exec "${cmd[@]}"
