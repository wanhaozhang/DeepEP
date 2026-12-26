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
        "balance.cpp",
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
