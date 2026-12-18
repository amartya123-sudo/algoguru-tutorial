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
    # TODO:
    # 1. Compute attention scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)).
    # 2. Apply a strict lower-triangular causal mask filling upper-triangular entries with -inf.
    # 3. Compute softmax over the last dimension and multiply by v.
    # 4. Return (output, attn_weights) if return_weights is True, else output.
    raise NotImplementedError("Implement causal_self_attention")


if __name__ == "__main__":
    q = torch.randn(1, 6, 16)
    k = torch.randn(1, 6, 16)
    v = torch.randn(1, 6, 16)
    out = causal_self_attention(q, k, v)
    print("Causal attention output shape:", out.shape)
