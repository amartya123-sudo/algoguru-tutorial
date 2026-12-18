import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head causal self-attention with head splitting and output projection."""

    def __init__(
        self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        # TODO:
        # 1. Verify d_model % n_heads == 0 and store d_model, n_heads, head_dim = d_model // n_heads.
        # 2. Define linear projections q_proj, k_proj, v_proj, and out_proj (d_model -> d_model).
        # 3. Register a causal lower-triangular buffer mask of shape (1, 1, block_size, block_size).
        raise NotImplementedError("Implement MultiHeadSelfAttention.__init__")

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-head causal self-attention to input tensor x of shape (B, T, d_model)."""
        # TODO:
        # 1. Project x to Q, K, V and reshape/transpose each to (B, n_heads, T, head_dim).
        # 2. Compute scaled dot-product attention with causal mask and softmax.
        # 3. Recombine heads to (B, T, d_model) and apply out_proj.
        # 4. Return (output, attn_weights) if return_weights is True, else output.
        raise NotImplementedError("Implement MultiHeadSelfAttention.forward")


if __name__ == "__main__":
    mha = MultiHeadSelfAttention(d_model=64, n_heads=4, block_size=32)
    x = torch.randn(2, 12, 64)
    y = mha(x)
    print("MHA output shape:", y.shape)
