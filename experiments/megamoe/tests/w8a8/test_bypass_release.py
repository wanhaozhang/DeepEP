from pathlib import Path
import re
import pytest

ROOT = Path(__file__).resolve().parents[2] / "csrc"
BF16 = ROOT / "kernels/mega_moe"
FLEX = ROOT / "w8a8/flexbal/kernels/mega_moe"
NATIVE = ROOT / "w8a8/native/kernels/mega_moe"


@pytest.mark.parametrize("root, path, target", [
    *((root, "stage/mega_moe_token_dispatch.hpp", "countTableReady") for root in (BF16, NATIVE, FLEX)),
    *((root, "mega_moe_wave_a8w8.hpp", "reinterpret_cast<__gm__ int32_t*>(SharedFlag(flag))")
      for root in (FLEX, NATIVE)),
    (FLEX, "common/mega_moe_gradient_tiles.hpp", "handoff->aiv0Done, OwnerReplyFor"),
    (FLEX, "common/mega_moe_gradient_tiles.hpp", "handoff->aiv0Done, int32_t(OwnerComplete)"),
    (FLEX, "stage/mega_moe_w8a8_vector_backward.hpp", "pair->mine, int32_t(next + OwnerDpTail::bias)"),
    (BF16, "mega_moe_bf16_backward.hpp", "DynamicOrderSlot(visit)"),
    (BF16, "mega_moe_bf16_backward.hpp", "W2StepSlot(visit)"),
    (BF16, "mega_moe_bf16_backward.hpp", "AicDoneSlot()"),
    (BF16, "stage/mega_moe_shared_bf16.hpp", "flags + worker"),
    (NATIVE, "stage/mega_moe_w8a8_schedule_backward.hpp", "dst, int32_t(pendingSequence)"),
])
def test_cross_core_bypass_release_fences(root, path, target):
    text = (root / path).read_text(encoding="utf-8")
    start = text.index("WriteGmByPassDCache(" + target)
    end = text.index(";", start) + 1
    fence = r"DataSyncBarrier<(?:AscendC::)?MemDsbT::ALL>\(\);"
    assert re.search(fence, "\n".join(text[:start].splitlines()[-6:]))
    assert re.search(fence, "\n".join(text[end:].splitlines()[:3]))


def test_issued_counter_follows_fix_credit():
    text = (BF16 / "common/gmm2_aiv_completion.hpp").read_text(encoding="utf-8")
    body = text.split("void Submit(", 1)[1].split("}", 1)[0]
    assert body.index("CrossCoreSetFlag") < body.index("WriteGmByPassDCache") < body.index("DataSyncBarrier")
