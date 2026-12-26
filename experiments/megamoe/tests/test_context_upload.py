"""Guard stream ordering of communication tables in all host plan variants."""

from pathlib import Path
import re

import pytest


CSRC = Path(__file__).resolve().parents[1] / "csrc"


@pytest.mark.parametrize(
    "source",
    [
        "plan_bf16.cpp",
        "plan_quantized.cpp",
        "w8a8/native/plan_quantized.cpp",
        "w8a8/flexbal/plan_quantized.cpp",
        "balance.cpp",
        "w8a8/flexbal/balance.cpp",
    ],
)
def test_plan_uses_ordered_context_upload(source):
    code = (CSRC / source).read_text(encoding="utf-8")
    assert '#include "context_upload.hpp"' in code
    assert "UploadContext(" in code
    assert not re.search(r"\baclrtMemcpy\s*\([^;]*\bACL_MEMCPY_HOST_TO_DEVICE\b", code)


def test_context_upload_uses_owned_pinned_storage():
    code = (CSRC / "context_upload.hpp").read_text(encoding="utf-8")
    assert "NPUGuard guard(like.device())" in code
    assert "sizeof(Context)" in code
    assert ".pinned_memory(true)" in code
    assert "device.copy_(cpu, /*non_blocking=*/true)" in code
    assert "aclrtMemcpy" not in code
    assert "aclrtSynchronize" not in code


def test_w8a8_stages_upload_header_for_both_variants():
    cmake = (CSRC.parent / "cmake/W8A8.cmake").read_text(encoding="utf-8")
    common = cmake.split("set(megamoe_headers", 1)[1].split(")", 1)[0]
    assert "context_upload.hpp" in common.split()


def test_shared_bf16_context_validates_identity_and_orders_foreign_streams():
    plan = (CSRC / "plan_bf16.cpp").read_text(encoding="utf-8")
    for check in ("address_ == address", "bytes_ == bytes", "rank_ == rank", "world_ == world_size"):
        assert check in plan
    assert "table.device() == like.device()" in plan
    assert "table.scalar_type() == torch::kUInt8" in plan
    assert "table.is_contiguous()" in plan
    assert "table.nbytes() == sizeof(Mc2Aclnn::Bf16MoeContext)" in plan
    assert "ready_.record(" in plan and "ready_.block(stream)" in plan
    for source in ("forward.cpp", "backward.cpp"):
        code = (CSRC / source).read_text(encoding="utf-8")
        assert "stream.unwrap() != context_->origin_" in code
        assert "recordStream(context.storage().data_ptr(), stream)" in code
