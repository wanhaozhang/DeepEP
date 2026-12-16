#!/usr/bin/env bash
# Standalone AIC-only benchmark. No SHMEM or training wheel is needed.
set -euo pipefail
sdk=${ASCEND_HOME_PATH:?source the CANN environment first}
here=$(cd "$(dirname "$0")" && pwd)
catlass=${CATLASS_ROOT:-"$here/../../../../third-party/catlass"}
out=${1:?usage: bash build.sh NEW_BUILD_DIRECTORY}
cc="$sdk/tools/bisheng_compiler/bin/bisheng"
test -x "$cc"
test -f "$catlass/include/catlass/catlass.hpp"
mkdir -- "$out"
kernel="$here/../../csrc/kernels/mega_moe"
"$cc" -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510 --cce-auto-infer-kernel-type=false \
    --cce-auto-sync=off -DL2_CACHE_HINT -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 \
    -DDETERMINISTIC_MODE=0 -DCATLASS_ARCH=3510 -DDEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=1 \
    -DDEEPEP_MEGAMOE_W8A8_DATA_STAGES=3 -DDEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=16 \
    -DDEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=1 -I"$kernel" -I"$catlass/include" \
    -I"$sdk/include" -I"$sdk/pkg_inc" -I"$sdk/pkg_inc/runtime" -I"$sdk/include/experiment/runtime" \
    -I"$sdk/aarch64-linux/asc/include" -I"$sdk/compiler/tikcpp/tikcfw" \
    -I"$sdk/compiler/tikcpp/tikcfw/interface" -I"$sdk/compiler/tikcpp/tikcfw/impl" \
    -c "$here/probe.cpp" -o "$out/probe.o"
"$cc" -shared --cce-fatobj-link "$out/probe.o" -L"$sdk/lib64" -lruntime -lascendcl -o "$out/libmatmulbench.so"
sha256sum "$here/probe.cpp" "$here/build.sh" "$kernel"/catlass_gmm/{block_mmad_mx,resource,w8a8_tuning,mega_moe_mx_row_pitch}.hpp \
    "$out/libmatmulbench.so" | tee "$out/SHA256SUMS"
