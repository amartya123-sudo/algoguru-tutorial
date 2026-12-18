import math
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(1)


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/mini_gpt"),
        Path("tutorials/mini_gpt/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        here = Path(__file__).resolve()
        candidates.append(here.parent.parent / "data")
        candidates.append(here.parent.parent.parent.parent / "project_data" / "mini_gpt")
    candidates.append(Path("/app/app/project_data/mini_gpt"))
    for candidate in candidates:
        if (candidate / "tiny_corpus.txt").exists():
            return candidate
    return Path("/app/app/project_data/mini_gpt")


DATA_DIR = resolve_data_dir()


class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: idx for idx, ch in enumerate(self.chars)}
        self.itos = {idx: ch for idx, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.itos[int(idx)] for idx in token_ids)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts]).to(torch.long)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts]).to(torch.long)
    return x, y


class TokenPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        return self.token_embedding(idx) + self.position_embedding(pos)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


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
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        block_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.embed = TokenPositionEmbedding(vocab_size, d_model, block_size)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, block_size, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.token_embedding.weight

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.drop(self.embed(idx))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = (
            F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if targets is not None
            else None
        )
        return logits, loss


def get_cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float = 5e-3,
    min_lr: float = 5e-4,
    warmup_steps: int = 10,
) -> float:
    """Compute learning rate with linear warmup followed by cosine annealing decay."""
    # TODO:
    # 1. If step < warmup_steps, scale linearly: max_lr * (step + 1) / warmup_steps.
    # 2. If step >= total_steps, return min_lr.
    # 3. Otherwise compute cosine decay from max_lr to min_lr.
    raise NotImplementedError("Implement get_cosine_lr")


def train_mini_gpt(
    corpus_text: str | None = None,
    steps: int = 60,
    batch_size: int = 16,
    block_size: int = 32,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    max_lr: float = 5e-3,
    min_lr: float = 5e-4,
    warmup_steps: int = 10,
    max_grad_norm: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train MiniGPT on tiny_corpus.txt with cosine LR decay and gradient norm clipping."""
    # TODO:
    # 1. Seed torch with seed, load DATA_DIR / "tiny_corpus.txt" if corpus_text is None,
    #    build CharTokenizer, and split encoded tokens 90/10 into train_data and val_data.
    # 2. Instantiate MiniGPT and AdamW optimizer.
    # 3. For each step, update param_group lr via get_cosine_lr, sample batch, forward,
    #    backward, clip gradients via torch.nn.utils.clip_grad_norm_, and optimizer.step().
    # 4. Return {"model": ..., "tokenizer": ..., "train_data": ..., "val_data": ...,
    #    "loss_history": ..., "lr_history": ..., "initial_loss": ..., "final_loss": ...}.
    raise NotImplementedError("Implement train_mini_gpt")


if __name__ == "__main__":
    result = train_mini_gpt(steps=60)
    print(
        f"Initial loss: {result['initial_loss']:.4f} -> Final loss: {result['final_loss']:.4f}"
    )
