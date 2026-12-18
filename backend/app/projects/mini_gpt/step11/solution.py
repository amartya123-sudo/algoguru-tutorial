import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(1)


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


class CachedCausalAttention(nn.Module):
    """Multi-head causal self-attention supporting incremental KV-cache decoding."""

    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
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

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Compute causal attention for new tokens x and return (output, (k, v)) cache."""
        batch_size, t_new, channels = x.shape

        q = self.q_proj(x).view(batch_size, t_new, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(x).view(batch_size, t_new, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(x).view(batch_size, t_new, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k_new], dim=2)
            v = torch.cat([v_past, v_new], dim=2)
            t_past = k_past.size(2)
        else:
            k, v = k_new, v_new
            t_past = 0

        t_total = k.size(2)
        if t_total > self.block_size:
            raise ValueError(
                f"Cached sequence length ({t_total}) exceeds block_size ({self.block_size})."
            )

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        q_pos = torch.arange(t_past, t_past + t_new, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t_total, device=x.device).unsqueeze(0)
        causal_mask = (k_pos <= q_pos).view(1, 1, t_new, t_total)
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(batch_size, t_new, channels)
        out = self.out_proj(out)
        return out, (k, v)


class CachedTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CachedCausalAttention(d_model, n_heads, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, new_cache


class CachedMiniGPT(nn.Module):
    """MiniGPT decoder supporting full forward passes and incremental KV-cached decoding."""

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
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [CachedTransformerBlock(d_model, n_heads, block_size) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run incremental forward pass using kv_caches and position offsets."""
        _, t_new = idx.shape
        if start_pos is None:
            start_pos = 0 if kv_caches is None else kv_caches[0][0].size(2)
        if start_pos + t_new > self.block_size:
            raise ValueError(
                f"Position {start_pos + t_new} exceeds block_size ({self.block_size})."
            )

        positions = torch.arange(start_pos, start_pos + t_new, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx, block in enumerate(self.blocks):
            layer_cache = None if kv_caches is None else kv_caches[layer_idx]
            x, updated_cache = block(x, kv_cache=layer_cache)
            new_caches.append(updated_cache)

        logits = self.lm_head(self.ln_f(x))
        return logits, new_caches

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(idx, kv_caches=None, start_pos=0)
        return logits


if __name__ == "__main__":
    model = CachedMiniGPT(vocab_size=60, d_model=64, n_heads=4, n_layers=2, block_size=32)
    model.eval()
    tokens = torch.randint(0, 60, (1, 10))
    with torch.no_grad():
        full_logits = model(tokens)
        prefill_logits, caches = model.forward_with_cache(tokens[:, :4])
        step_logits = [prefill_logits]
        for t in range(4, 10):
            nxt, caches = model.forward_with_cache(tokens[:, t : t + 1], kv_caches=caches)
            step_logits.append(nxt)
        cached_logits = torch.cat(step_logits, dim=1)
        diff = (full_logits - cached_logits).abs().max().item()
        assert diff < 1e-4
    print(f"Max KV-cache logit difference: {diff:.2e}")
