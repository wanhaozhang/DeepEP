"""Host-only checks for W8A8 selection and the shared public buffer ABI."""

import inspect
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import api
from deep_ep_experimental.megamoe._native import api as native


@pytest.mark.parametrize("positional", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_native_plan_selected_at_construction(monkeypatch, positional, explicit):
    monkeypatch.setattr(native.SymmBuffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(native.SymmBuffer, "__del__", lambda _: None)
    args = (object(), 64, 512, 6, 4096, 2048)
    options = {"need_grad": True}
    if explicit:
        options["flexbal"] = False
    if positional:
        args += (0, "fp8xfp8")
    else:
        options["mma_type"] = "fp8xfp8"
    buf = api.SymmBuffer(*args, **options)
    assert isinstance(buf, api.SymmBuffer)
    assert type(buf) is native.SymmBuffer
    assert buf._training_api is native
    assert inspect.signature(api.SymmBuffer).parameters["flexbal"].default is False
    assert native._MegaRuntime is api._MegaRuntime
    op = Mock()
    monkeypatch.setattr(native, "fp8_fp4_mega_moe", op)
    weights, grad = object(), object()
    api.fp8_fp4_mega_moe(None, None, None, buf, prepared_weights=weights, weight_grad_out=grad)
    assert op.call_args.args[3] is buf
    assert op.call_args.kwargs["prepared_weights"] is weights
    assert op.call_args.kwargs["weight_grad_out"] is grad


@pytest.mark.parametrize("mma,training", [("fp8xfp8", False), ("bf16xbf16", True), ("fp8xfp4", False)])
def test_original_abis_keep_their_plan(monkeypatch, mma, training):
    monkeypatch.setattr(api.SymmBuffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(api.SymmBuffer, "__del__", lambda _: None)
    buf = api.SymmBuffer(mma_type=mma, need_grad=training)
    assert type(buf) is api.SymmBuffer
    assert buf._training_api is None


def test_reject_non_boolean_selection():
    with pytest.raises(TypeError, match="flexbal"):
        api.SymmBuffer(mma_type="fp8xfp8", need_grad=True, flexbal=1)
