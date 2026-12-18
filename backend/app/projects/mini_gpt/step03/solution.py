import torch
import torch.nn as nn

torch.manual_seed(42)


class TokenPositionEmbedding(nn.Module):
    """Sum token embeddings and learned positional embeddings for sequences up to block_size."""

    def __init__(self, vocab_size: int, d_model: int, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Return combined (B, T, d_model) embeddings for token IDs idx of shape (B, T)."""
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.block_size})."
            )
        positions = torch.arange(seq_len, device=idx.device)
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(positions)
        return tok_emb + pos_emb


if __name__ == "__main__":
    embed = TokenPositionEmbedding(vocab_size=60, d_model=64, block_size=32)
    sample_idx = torch.randint(0, 60, (2, 16))
    out = embed(sample_idx)
    assert out.shape == (2, 16, 64)
    print("Embedding output shape:", out.shape)
