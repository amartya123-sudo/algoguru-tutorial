import torch
import torch.nn as nn

torch.manual_seed(42)


class FeedForward(nn.Module):
    """Position-wise GELU feed-forward network (d_model -> 4 * d_model -> d_model)."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward MLP independently at each sequence position."""
        return self.net(x)


if __name__ == "__main__":
    ffn = FeedForward(d_model=64)
    x = torch.randn(2, 10, 64)
    y = ffn(x)
    assert y.shape == (2, 10, 64)
    print("FeedForward output shape:", y.shape)
