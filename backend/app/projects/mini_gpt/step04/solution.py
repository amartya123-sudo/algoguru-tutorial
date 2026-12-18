import math
import torch
import torch.nn.functional as F

torch.manual_seed(42)


def causal_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product causal self-attention for (B, T, d_k) or (B, H, T, d_k)."""
    d_k = q.size(-1)
    seq_len = q.size(-2)

    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~causal_mask, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    output = attn_weights @ v

    if return_weights:
        return output, attn_weights
    return output


if __name__ == "__main__":
    q = torch.randn(1, 6, 16)
    k = torch.randn(1, 6, 16)
    v = torch.randn(1, 6, 16)
    out = causal_self_attention(q, k, v)
    k_future = k.clone()
    v_future = v.clone()
    k_future[:, 3:, :] += 25.0
    v_future[:, 3:, :] -= 10.0
    out_future = causal_self_attention(q, k_future, v_future)
    assert torch.allclose(out[:, :3, :], out_future[:, :3, :], atol=1e-6)
    print("Causal attention output shape:", out.shape)
