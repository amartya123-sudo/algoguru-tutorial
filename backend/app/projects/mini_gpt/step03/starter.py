import torch
import torch.nn as nn

torch.manual_seed(42)


class TokenPositionEmbedding(nn.Module):
    """Sum token embeddings and learned positional embeddings for sequences up to block_size."""

    def __init__(self, vocab_size: int, d_model: int, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        # TODO: Initialize self.token_embedding = nn.Embedding(vocab_size, d_model)
        # and self.position_embedding = nn.Embedding(block_size, d_model).
        raise NotImplementedError("Implement TokenPositionEmbedding.__init__")

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return combined (B, T, d_model) embeddings for token IDs idx of shape (B, T)."""
        # TODO: Validate T <= self.block_size, compute positions = torch.arange(T, device=idx.device),
        # and return self.token_embedding(idx) + self.position_embedding(positions).
        raise NotImplementedError("Implement TokenPositionEmbedding.forward")


if __name__ == "__main__":
    embed = TokenPositionEmbedding(vocab_size=60, d_model=64, block_size=32)
    sample_idx = torch.randint(0, 60, (2, 16))
    out = embed(sample_idx)
    print("Embedding output shape:", out.shape)
