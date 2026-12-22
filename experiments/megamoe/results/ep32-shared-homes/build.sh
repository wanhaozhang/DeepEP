#!/usr/bin/env bash
# Run in an initialized CANN environment with a pinned SHMEM SDK.
set -eo pipefail
src=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$src"
: "${WORK:?Set WORK to an absolute output directory outside the checkout}"
[[ "$WORK" = /* ]]
export SHMEM_ROOT="${SHMEM_ROOT:-$src/third-party/shmem/install/shmem}"
export CATLASS_ROOT="${CATLASS_ROOT:-$src/third-party/catlass}"
test -f "$SHMEM_ROOT/deepep-sdk.json"
test -f "$SHMEM_ROOT/lib/libshmem.so"
test "$(git -C "$CATLASS_ROOT" rev-parse HEAD)" = 2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1
sha256sum -c - <<'CHECKS'
efe01e843568cc8ff9cd59df4adf39c1a1054989fc76b128a3572a99146d45df  experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_gradient_tiles.hpp
7f1188fa531921ea3a4d6ef488ede257b1a59aa86c36fa5a29cfe0a2a6bff695  experiments/megamoe/csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp
CHECKS
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON DEEPEP_MEGAMOE_UDMA=ON
export DEEPEP_MEGAMOE_BUILD_MODE=w8a8_train DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_MEGAMOE_TIMER_DETAIL=OFF
export MAX_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
export DEEPEP_MEGAMOE_OBJECT_CACHE="$WORK/cache-S4"
mkdir -p "$WORK"
mkdir "$WORK/wheel-S4" "$WORK/pkg-S4"
python -m pip wheel --no-build-isolation --no-deps . -w "$WORK/wheel-S4"
wheels=("$WORK"/wheel-S4/*.whl)
test "${#wheels[@]}" = 1
python -m zipfile -e "${wheels[0]}" "$WORK/pkg-S4"
sha256sum "${wheels[0]}" "$WORK/pkg-S4/deep_ep_experimental/megamoe/libmegamoe_kernel.so"
