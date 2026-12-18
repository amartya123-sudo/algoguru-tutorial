import torch
import torch.nn as nn

torch.manual_seed(42)


class FeedForward(nn.Module):
    """Position-wise GELU feed-forward network (d_model -> 4 * d_model -> d_model)."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        # TODO: Build self.net as nn.Sequential(
        #     nn.Linear(d_model, 4 * d_model),
        #     nn.GELU(),
        #     nn.Linear(4 * d_model, d_model),
        #     nn.Dropout(dropout),
        # )
        raise NotImplementedError("Implement FeedForward.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward MLP independently at each sequence position."""
        # TODO: Return self.net(x)
        raise NotImplementedError("Implement FeedForward.forward")


if __name__ == "__main__":
    ffn = FeedForward(d_model=64)
    x = torch.randn(2, 10, 64)
    y = ffn(x)
    print("FeedForward output shape:", y.shape)
