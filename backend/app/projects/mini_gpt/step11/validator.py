import torch


def validate(namespace):
    CachedCausalAttention = namespace.get("CachedCausalAttention")
    CachedMiniGPT = namespace.get("CachedMiniGPT")
    assert isinstance(CachedCausalAttention, type), "Define a class named 'CachedCausalAttention'."
    assert isinstance(CachedMiniGPT, type), "Define a class named 'CachedMiniGPT'."

    try:
        torch.manual_seed(42)
        attn = CachedCausalAttention(d_model=64, n_heads=4, block_size=32)
        attn.eval()
        x_seq = torch.randn(2, 10, 64)
        with torch.no_grad():
            full_attn_out, full_kv = attn(x_seq)
            assert full_kv[0].shape == (2, 4, 10, 16), (
                f"Expected cached key shape (2, 4, 10, 16), got {tuple(full_kv[0].shape)}."
            )

            out_pre, cache = attn(x_seq[:, :3, :])
            outs = [out_pre]
            for t in range(3, 10):
                step_out, cache = attn(x_seq[:, t : t + 1, :], kv_cache=cache)
                assert cache[0].size(2) == t + 1, (
                    f"Expected KV cache sequence length {t + 1}, got {cache[0].size(2)}."
                )
                outs.append(step_out)
            inc_attn_out = torch.cat(outs, dim=1)
            attn_diff = (full_attn_out - inc_attn_out).abs().max().item()
            assert attn_diff < 1e-4, (
                f"CachedCausalAttention step-by-step output diverged from full pass (diff={attn_diff:.2e})."
            )

        model = CachedMiniGPT(vocab_size=60, d_model=64, n_heads=4, n_layers=2, block_size=32)
        model.eval()
        tokens = torch.randint(0, 60, (1, 14))
        with torch.no_grad():
            uncached_logits = model(tokens)
            prefill_logits, caches = model.forward_with_cache(tokens[:, :5])
            chunks = [prefill_logits]
            for t in range(5, 14):
                nxt_logits, caches = model.forward_with_cache(
                    tokens[:, t : t + 1], kv_caches=caches
                )
                chunks.append(nxt_logits)
            cached_logits = torch.cat(chunks, dim=1)
            logit_diff = (uncached_logits - cached_logits).abs().max().item()
            assert logit_diff < 1e-4, (
                f"Cached decoding logits differed from uncached forward pass (max diff={logit_diff:.2e} >= 1e-4)."
            )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"KV-cache validation failed: {exc}") from exc

    return "Excellent! Incremental KV-cache decoding matches full forward logits within 1e-4."
