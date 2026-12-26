"""Host-only checks for W8A8 selection and the shared public buffer ABI."""

import inspect
from types import SimpleNamespace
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


def test_flexbal_uses_its_own_plan_and_shared_runtime(monkeypatch):
    from deep_ep_experimental.megamoe._flexbal import api as flex

    monkeypatch.setattr(flex.SymmBuffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(flex.SymmBuffer, "__del__", lambda _: None)
    buf = api.SymmBuffer(object(), 64, 512, 6, 4096, 2048, mma_type="fp8xfp8", need_grad=True, flexbal=True)
    assert type(buf) is flex.SymmBuffer
    assert isinstance(buf, api.SymmBuffer)
    assert buf._training_api is flex
    assert flex._MegaRuntime is api._MegaRuntime
    op = Mock()
    monkeypatch.setattr(flex, "mega_moe", op)
    api.mega_moe(None, None, None, None, None, buf)
    assert op.call_args.args[5] is buf


def test_prepared_weight_types_shared_between_variants():
    pytest.importorskip("torch")
    from deep_ep_experimental.megamoe._flexbal import _w8a8 as flex
    from deep_ep_experimental.megamoe._native import _w8a8 as plain

    assert flex.PreparedW8A8Weight is plain.PreparedW8A8Weight
    assert flex.PreparedSharedW8A8Weights is plain.PreparedSharedW8A8Weights


@pytest.mark.parametrize("mode", ["flexbal_train", "flexbal_dev", "w8a8_train", "train", "full"])
def test_flexbal_extension_ownership(monkeypatch, mode):
    from deep_ep_experimental.megamoe._flexbal import api as flex

    primary = mode not in ("train", "full")
    main = SimpleNamespace(build_mode=mode, api_protocol=16 if primary else 6)
    extra = SimpleNamespace(build_mode=mode, api_protocol=16)
    modules = {api.__package__ + "._C": main}
    if not primary:
        modules[".._flexbal_C"] = extra
    loader = Mock(side_effect=lambda name, *args: modules[name])
    for module in (api, flex):
        monkeypatch.setattr(module, "require_native", lambda _: SimpleNamespace(create_megamoe_runtime=True))
        monkeypatch.setattr(module, "importlib", SimpleNamespace(import_module=loader))
        module._extension.cache_clear()
    try:
        assert api.build_mode() == mode
        assert flex._extension() is (main if primary else extra)
        assert loader.call_count == (1 if primary else 2)
        if primary:
            assert flex.build_mode() == mode
        api._extension.cache_clear()
        main.api_protocol = 6 if primary else 16
        with pytest.raises(RuntimeError, match="versions differ"):
            api._extension()
    finally:
        api._extension.cache_clear()
        flex._extension.cache_clear()


def test_offline_shared_snapshot_uses_flexbal_without_changing_native(monkeypatch):
    from deep_ep_experimental.megamoe._flexbal import api as flex

    shared = (object(), object())
    routed = (object(), object())
    snapshot = Mock()
    plain = Mock()
    monkeypatch.setattr(flex, "prepare_w8a8_weights", snapshot)
    monkeypatch.setattr(native, "prepare_w8a8_weights", plain)
    assert api.prepare_w8a8_weights(*routed, shared_weights=shared) is snapshot.return_value
    snapshot.assert_called_once_with(*routed, shared_weights=shared)
    options = dict(sym_buffer=None, symmetric_layer=None, shared_weights=shared, weight_quant="2d")
    assert api.prepare_w8a8_weights(*routed, **options) is snapshot.return_value
    snapshot.assert_called_with(*routed, **options)
    assert api.prepare_w8a8_weights(*routed) is plain.return_value
    plain.assert_called_once_with(*routed)


@pytest.mark.parametrize("phase", ["both", "forward", "backward", "backward_recompute"])
def test_offline_shared_phase_reaches_both_quantizers(monkeypatch, phase):
    pytest.importorskip("torch")
    from deep_ep_experimental.megamoe._flexbal import _w8a8, _w8a8_flexbal

    routed, shared = Mock(), Mock()
    monkeypatch.setattr(_w8a8, "prepare_weights", routed)
    monkeypatch.setattr(_w8a8_flexbal, "prepare_shared_weights", shared)
    w1, w2 = SimpleNamespace(device="cpu"), object()
    pair = (object(), object())
    assert api.prepare_w8a8_weights(w1, w2, phase=phase, shared_weights=pair) is shared.return_value
    routed.assert_called_once_with(w1, w2, "2d", phase=phase)
    shared.assert_called_once_with(routed.return_value, pair, "cpu", phase=phase)
