import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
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
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        out = self.attn_dropout(attn_weights) @ v
        out = self.resid_dropout(self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C)))
        if return_weights:
            return out, attn_weights
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block with residual connections around attention and FFN."""

    def __init__(
        self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        # TODO: Initialize self.ln1, self.attn, self.ln2, and self.ffn.
        raise NotImplementedError("Implement TransformerBlock.__init__")

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply pre-LN attention residual followed by pre-LN FFN residual."""
        # TODO:
        # 1. Compute attn_out (and optional attn_weights) on self.ln1(x), then add residual x.
        # 2. Compute self.ffn(self.ln2(x)), then add residual x.
        # 3. Return (x, attn_weights) if return_weights is True, else x.
        raise NotImplementedError("Implement TransformerBlock.forward")


if __name__ == "__main__":
    block = TransformerBlock(d_model=64, n_heads=4, block_size=32)
    x = torch.randn(2, 12, 64)
    y = block(x)
    print("TransformerBlock output shape:", y.shape)
