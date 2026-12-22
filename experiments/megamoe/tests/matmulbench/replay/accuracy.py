"""Check the six shared GMMs outside timing, after mode 2 has populated the arena.

The reference uses the actual E4M3 operands and E8M0 bytes, including the
quantized activation outputs. It checks GEMM math and layout, not SwiGLU math.
"""


def validate(op, b, plan):
    """Return per-output counts of bitwise mismatches, in BF16 or FP32 elements."""
    import torch
    import torch_npu

    if op not in ("fwd", "bwd"):
        raise ValueError(op)
    m, h, f = plan.tokens, plan.hidden, plan.ffn
    suffix = "_scale" if op == "fwd" else "_s"

    def pair(name, rows, k, *, join_k=False):
        # For dX only, both operands store Gate and Up in separate planes.
        # Concatenate their K axes while still byte tensors. Some NPU stacks
        # do not support cat/transpose copies of float8 data directly.
        def matrix(raw, cols):
            if raw.dtype != torch.uint8 or not raw.is_contiguous():
                raise ValueError(f"{name} must be a contiguous byte view")
            if join_k:
                planes = raw.view(2, rows, cols)
                return torch.cat((planes[0], planes[1]), dim=1)
            return raw.view(rows, cols)

        q = matrix(b[name], k).view(torch.float8_e4m3fn)
        scale = matrix(b[name + suffix], k // 32).view(rows, -1, 2)
        return q, scale

    def mm(left, right, dtype=torch.bfloat16):
        x, sx = left
        w, sw = right
        if x.size(1) != w.size(1):
            raise ValueError((x.shape, w.shape))
        result = torch_npu.npu_quant_matmul(
            x,
            w.T,
            sw.transpose(0, 1),
            pertoken_scale=sx,
            output_dtype=dtype,
            group_sizes=[1, 1, 32],
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        )
        if result.dtype != dtype or result.shape != (x.size(0), w.size(0)):
            raise ValueError((result.dtype, result.shape))
        return result

    def mismatches(actual, ref):
        # Integer views preserve signed zero and every FP32 mantissa bit.
        word = torch.int32 if ref.dtype == torch.float32 else torch.int16
        expected = ref.contiguous().view(word)
        got = actual.view(word).view_as(expected)
        return int((got != expected).sum().item())

    with torch.no_grad():
        if op == "fwd":
            x = pair("sh_x", m, h)
            w1, s1 = pair("sh_w1", 2 * f, h)
            # Projections write [2, M, F], not [M, 2F].
            planes = b["sh_gate_up"].view(2, -1)
            gate_up = 0
            for side in range(2):
                part = slice(side * f, (side + 1) * f)
                gate_up += mismatches(planes[side], mm(x, (w1[part], s1[part])))
            down = mm(pair("sh_act", m, f), pair("sh_w2", h, f))
            return {"sh_gate_up": gate_up, "sh_down": mismatches(b["sh_down"], down)}

        def check(name, left, right, dtype=torch.bfloat16):
            return mismatches(b[name], mm(left, right, dtype))

        # dX reduces all 2F columns together, with one BF16 rounding.
        # Token-axis operands of dW1 and dW2 already have K=M. Their
        # outputs are the non-transposed [2F,H] and [H,F] FP32 matrices.
        return {
            "shared_dhp": check("shared_dhp", pair("shared_mxDy", m, h), pair("shared_mxW2T", f, h)),
            "shared_dx": check(
                "shared_dx", pair("shared_mxDz", m, f, join_k=True), pair("shared_mxW1T", h, f, join_k=True)
            ),
            "shared_dw1": check(
                "shared_dw1", pair("shared_mxDzToken", 2 * f, m), pair("shared_mxXToken", h, m), torch.float32
            ),
            "shared_dw2": check(
                "shared_dw2",
                pair("shared_mxDyToken", h, m),
                pair("shared_mxActivationToken", f, m),
                torch.float32,
            ),
        }
