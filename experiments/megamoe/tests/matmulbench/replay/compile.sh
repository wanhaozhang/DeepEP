#!/usr/bin/env bash
# Standalone 950DT probes. Invoked inside a fresh per-plan build directory.
set -euo pipefail
srcdir=$(cd "$(dirname "$0")" && pwd)
m=$(cd "$srcdir/../../.." && pwd)
repo=$(cd "$m/../.." && pwd)
sdk=${ASCEND_HOME_PATH:?source CANN first}
catlass=${CATLASS_ROOT:-"$repo/third-party/catlass"}
test -f "$catlass/include/catlass/catlass.hpp"
k="$m/csrc/kernels/mega_moe"
common="$sdk/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
cc="$sdk/tools/bisheng_compiler/bin/bisheng"
args=(-O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false --cce-auto-sync=off
-DL2_CACHE_HINT -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1 -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
-DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0 -DCATLASS_ARCH=3510
-DDEEPEP_MEGAMOE_TRAIN_ONLY=1 -DDEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0
-I. -I"$repo" -I"$m/csrc" -I"$k" -I"$catlass/include" -I"$catlass/examples/common"
-I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/include/experiment/runtime" -I"$sdk/pkg_inc/runtime"
-I"$sdk/include/op_common" -I"$sdk/pkg_inc/op_common" -I"$sdk/compiler/ascendc/act" -I"$sdk/aarch64-linux/asc/atcos"
-I"$common" -I"$common/tensor_api" -I"$common/tensor_api/include" -I"$m" -I"$k/common" -I"$sdk/pkg_inc/runtime/runtime"
-I"$sdk/aarch64-linux/include" -I"$sdk/aarch64-linux/pkg_inc" -I"$sdk/aarch64-linux/pkg_inc/runtime" -I"$sdk/aarch64-linux/asc/include"
-I"$sdk/compiler/tikcpp" -I"$sdk/compiler/tikcpp/tikcfw" -I"$sdk/compiler/tikcpp/tikcfw/interface" -I"$sdk/compiler/tikcpp/tikcfw/impl")
for hdr in "$sdk"/{compiler,aarch64-linux}/tikcpp/tikcfw/lib/ascendc_api_version.h;do
 if [ -f "$hdr" ];then
  api=$(awk '/^#define ASCENDC_API_VERSION [0-9]+/ {print $3}' "$hdr")
  if [ -n "$api" ];then args+=("-DASCENDC_API_VERSION=$api");fi
  break
 fi
done
if [[ $1 != pipeline ]]; then
    defs=()
    if [[ $1 != gemm ]]; then defs+=(-DBENCH_WAVE); fi
    "$cc" -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false \
    --cce-auto-sync=off -DL2_CACHE_HINT -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 \
    -DDETERMINISTIC_MODE=0 -DCATLASS_ARCH=3510 -I"$k" -I"$catlass/include" \
    -I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/pkg_inc/runtime" -I"$sdk/include/experiment/runtime" \
    -I"$sdk/aarch64-linux/asc/include" -I"$sdk/compiler/tikcpp/tikcfw" \
    -I"$sdk/compiler/tikcpp/tikcfw/interface" -I"$sdk/compiler/tikcpp/tikcfw/impl" \
    -I. -I"$repo" "${defs[@]}" -c "$srcdir/matrix.cpp" -o matrix.o
    "$cc" -shared --cce-fatobj-link matrix.o -L"$sdk/lib64" -lruntime -lascendcl -o matrix.so
fi
if [[ $1 == all || $1 == pipeline ]]; then
    # MxReplica is declared in the training types even with no active replicas.
    shmem=${SHMEM_ROOT:-"$repo/third-party/shmem/install/shmem"}
    test -f "$shmem/include/shmem.h" || { echo "Set SHMEM_ROOT to the training SHMEM SDK" >&2; exit 1; }
    args+=(-I"$shmem/include" -I"$shmem/src" -I"$shmem/src/device" -I"$shmem/src/device_simt")
    for op in fwd bwd; do
        "$cc" "${args[@]}" -c "$srcdir/$op.cpp" -o "$op.o"
        "$cc" -shared --cce-fatobj-link "$op.o" -L"$sdk/lib64" -lruntime -lascendcl -o "$op.so"
    done
fi
