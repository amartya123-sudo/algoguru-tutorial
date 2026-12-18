import math
import torch
import torch.nn.functional as F


def validate(namespace):
    causal_self_attention = namespace.get("causal_self_attention")
    assert callable(causal_self_attention), "Define a function named 'causal_self_attention'."

    try:
        torch.manual_seed(42)
        q = torch.randn(2, 8, 16)
        k = torch.randn(2, 8, 16)
        v = torch.randn(2, 8, 16)
        out = causal_self_attention(q, k, v)
        assert isinstance(out, torch.Tensor), "causal_self_attention(q, k, v) must return a Tensor."
        assert out.shape == (2, 8, 16), f"Expected shape (2, 8, 16), got {tuple(out.shape)}."

        # Strict causal masking check: mutating future tokens cannot change past outputs
        q_mut, k_mut, v_mut = q.clone(), k.clone(), v.clone()
        q_mut[:, 4:, :] += 12.0
        k_mut[:, 4:, :] -= 15.0
        v_mut[:, 4:, :] += 30.0
        out_mut = causal_self_attention(q_mut, k_mut, v_mut)
        assert torch.allclose(out[:, :4, :], out_mut[:, :4, :], atol=1e-6), (
            "Future tokens leaked into past attention outputs! Check your lower-triangular mask."
        )

        # Analytical scaling check on 4D tensor (B=1, H=2, T=3, d_k=4)
        q4 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]])
        k4 = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]]])
        v4 = torch.tensor([[[[10.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0], [30.0, 0.0, 0.0, 0.0]]]])
        expected_scores = (q4 @ k4.transpose(-2, -1)) / math.sqrt(4.0)
        mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))
        expected_out = F.softmax(expected_scores.masked_fill(~mask, float("-inf")), dim=-1) @ v4
        actual_out = causal_self_attention(q4, k4, v4)
        assert torch.allclose(actual_out, expected_out, atol=1e-5), (
            "Attention values do not match scaled dot-product formula (did you divide by sqrt(d_k)?)."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"causal_self_attention validation failed: {exc}") from exc

    return "Awesome! Scaled dot-product attention enforces strict causal lower-triangular masking."
