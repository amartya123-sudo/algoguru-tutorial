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
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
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
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        if return_weights:
            return out, attn
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_weights:
            attn_out, weights = self.attn(self.ln1(x), return_weights=True)
            x = x + attn_out
            x = x + self.ffn(self.ln2(x))
            return x, weights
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
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.embed = TokenPositionEmbedding(vocab_size, d_model, block_size)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, block_size) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.embed.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        x = self.embed(idx)
        attentions: list[torch.Tensor] = []
        for block in self.blocks:
            if return_attentions:
                x, weights = block(x, return_weights=True)
                attentions.append(weights)
            else:
                x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = (
            F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if targets is not None
            else None
        )
        if return_attentions:
            return logits, loss, attentions
        return logits, loss


def evaluate_perplexity_and_attention(
    model: nn.Module,
    tokenizer: CharTokenizer,
    val_text: str,
    block_size: int = 32,
    top_k_pairs: int = 5,
) -> dict[str, Any]:
    """Evaluate validation cross-entropy loss, perplexity, and top-attended causal pairs."""
    token_ids = tokenizer.encode(val_text)
    if len(token_ids) < 2:
        raise ValueError("val_text must contain at least 2 tokens.")

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    top_attended: list[dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(token_ids) - 1, block_size):
            end = min(start + block_size, len(token_ids) - 1)
            x_ids = token_ids[start:end]
            y_ids = token_ids[start + 1 : end + 1]
            xb = torch.tensor([x_ids], dtype=torch.long)
            yb = torch.tensor([y_ids], dtype=torch.long)

            if start == 0:
                logits, _, attentions = model(xb, return_attentions=True)
                mean_attn = attentions[-1][0].mean(dim=0)
                seq_len = mean_attn.size(0)
                q_start = 1 if seq_len > 1 else 0
                candidates: list[tuple[float, int, int]] = []
                for q_pos in range(q_start, seq_len):
                    for k_pos in range(q_pos + 1):
                        candidates.append(
                            (float(mean_attn[q_pos, k_pos].item()), q_pos, k_pos)
                        )
                candidates.sort(key=lambda item: item[0], reverse=True)
                for weight, q_pos, k_pos in candidates[:top_k_pairs]:
                    top_attended.append(
                        {
                            "query_pos": q_pos,
                            "key_pos": k_pos,
                            "query_token": tokenizer.decode([x_ids[q_pos]]),
                            "key_token": tokenizer.decode([x_ids[k_pos]]),
                            "weight": round(weight, 4),
                        }
                    )
            else:
                logits, _ = model(xb)

            nll = F.cross_entropy(
                logits.view(-1, logits.size(-1)), yb.view(-1), reduction="sum"
            )
            total_nll += float(nll.item())
            total_tokens += yb.numel()

    avg_loss = total_nll / total_tokens
    perplexity = math.exp(avg_loss)
    return {
        "loss": round(avg_loss, 6),
        "perplexity": round(perplexity, 6),
        "num_tokens": total_tokens,
        "top_attended": top_attended,
    }


if __name__ == "__main__":
    text = (DATA_DIR / "tiny_corpus.txt").read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    gpt = MiniGPT(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=2, block_size=32)
    report = evaluate_perplexity_and_attention(gpt, tok, text[-400:], block_size=32)
    assert abs(report["perplexity"] - math.exp(report["loss"])) < 1e-2
    assert len(report["top_attended"]) == 5
    print("Evaluation Report:", report)
