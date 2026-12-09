import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models import minicpm5
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def make_attention_fixture(*, num_tokens, dtype, gated=True):
    torch.manual_seed(0)
    q_size, kv_size = 4096, 256
    qkv = torch.randn(
        num_tokens,
        (2 if gated else 1) * q_size + 2 * kv_size,
        dtype=dtype,
        device="cuda",
    )
    attention = torch.randn(num_tokens, q_size, dtype=dtype, device="cuda")
    hidden = torch.zeros(num_tokens, 2048, dtype=dtype, device="cuda")
    layer = SimpleNamespace(
        q_size=q_size,
        kv_size=kv_size,
        num_heads=32,
        head_dim=128,
        use_gated_attention=gated,
        qkv_proj=lambda _: (qkv, None),
        rotary_emb=lambda positions, q, k: (q, k),
        attn=lambda q, k, v, batch: attention,
        o_proj=lambda output: (output[:, :2048].clone(), None),
    )
    return layer, hidden, qkv, attention


class TestMiniCPM5AttentionGate(CustomTestCase):
    def test_bf16_gate_preserves_qkv_view_and_eager_result(self):
        """The model must pass the packed gate view without changing torch rounding."""
        layer, hidden, qkv, attention = make_attention_fixture(
            num_tokens=17, dtype=torch.bfloat16
        )
        gate = qkv[:, :8192].unflatten(-1, (32, 256)).chunk(2, dim=-1)[1]
        expected = (attention * torch.sigmoid(gate.flatten(-2)))[:, :2048]
        positions = torch.arange(17, device="cuda")
        qkv_before, attention_before = qkv.clone(), attention.clone()

        with patch.object(
            minicpm5, "fused_sigmoid_mul", wraps=minicpm5.fused_sigmoid_mul
        ) as fused:
            actual = minicpm5.MiniCPM5Attention.forward(layer, positions, hidden, None)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(qkv, qkv_before, rtol=0, atol=0)
        torch.testing.assert_close(attention, attention_before, rtol=0, atol=0)
        fused.assert_called_once()
        passed_gate = fused.call_args.args[1]
        self.assertEqual(passed_gate.shape, (17, 32, 128))
        self.assertEqual(passed_gate.stride(), (8704, 256, 1))
        self.assertEqual(
            passed_gate.untyped_storage().data_ptr(), qkv.untyped_storage().data_ptr()
        )

    def test_fp16_gate_retains_eager_rounding(self):
        """FP16 midpoint inputs must stay on the torch sigmoid-then-multiply path."""
        layer, hidden, qkv, attention = make_attention_fixture(
            num_tokens=17, dtype=torch.float16
        )
        gate = qkv[:, :8192].unflatten(-1, (32, 256)).chunk(2, dim=-1)[1]
        gate[..., 0] = 0.0068359375
        gate[..., 1] = -0.00634765625
        attention.fill_(1)
        expected = torch.sigmoid(gate.flatten(-2))[:, :2048]
        positions = torch.arange(17, device="cuda")

        with patch.object(
            minicpm5,
            "fused_sigmoid_mul",
            side_effect=AssertionError("FP16 must keep the eager gate path"),
        ):
            actual = minicpm5.MiniCPM5Attention.forward(layer, positions, hidden, None)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ungated_attention_does_not_apply_gate(self):
        layer, hidden, _, attention = make_attention_fixture(
            num_tokens=17, dtype=torch.bfloat16, gated=False
        )
        positions = torch.arange(17, device="cuda")
        with patch.object(
            minicpm5,
            "fused_sigmoid_mul",
            side_effect=AssertionError("Ungated attention must not apply a gate"),
        ):
            actual = minicpm5.MiniCPM5Attention.forward(layer, positions, hidden, None)

        torch.testing.assert_close(actual, attention[:, :2048], rtol=0, atol=0)

    def test_empty_batch_returns_without_projection(self):
        layer, hidden, _, _ = make_attention_fixture(num_tokens=0, dtype=torch.bfloat16)
        positions = torch.empty(0, dtype=torch.long, device="cuda")
        with patch.object(
            layer,
            "qkv_proj",
            side_effect=AssertionError("An empty batch must not launch projection"),
        ):
            actual = minicpm5.MiniCPM5Attention.forward(layer, positions, hidden, None)

        self.assertIs(actual, hidden)


if __name__ == "__main__":
    unittest.main()
