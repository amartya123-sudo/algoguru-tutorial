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
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})."
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.block_size = block_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-head causal self-attention to input tensor x of shape (B, T, d_model)."""
        batch_size, seq_len, channels = x.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
            )

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        attn_dropped = self.attn_dropout(attn_weights)

        out = attn_dropped @ v
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        out = self.resid_dropout(self.out_proj(out))

        if return_weights:
            return out, attn_weights
        return out


if __name__ == "__main__":
    mha = MultiHeadSelfAttention(d_model=64, n_heads=4, block_size=32)
    x = torch.randn(2, 12, 64)
    y, weights = mha(x, return_weights=True)
    assert y.shape == (2, 12, 64)
    assert weights.shape == (2, 4, 12, 12)
    print("MHA output shape:", y.shape, "Weights shape:", weights.shape)
