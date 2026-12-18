import torch


def validate(namespace):
    get_batch = namespace.get("get_batch")
    assert callable(get_batch), "Define a function named 'get_batch'."

    try:
        torch.manual_seed(42)
        seq = torch.arange(100, dtype=torch.long)
        x, y = get_batch(seq, block_size=8, batch_size=4)
        assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor), (
            "get_batch must return two torch.Tensor objects (x, y)."
        )
        assert x.shape == (4, 8) and y.shape == (4, 8), (
            f"Expected shapes (4, 8), got x={tuple(x.shape)}, y={tuple(y.shape)}."
        )
        assert x.dtype == torch.long and y.dtype == torch.long, (
            f"Expected torch.long tensors, got x={x.dtype}, y={y.dtype}."
        )
        assert torch.equal(y, x + 1), (
            "Target tensor y must be shifted by +1 token relative to input x."
        )

        custom = torch.tensor([5, 11, 17, 23, 29, 31, 37, 41, 43, 47], dtype=torch.long)
        x2, y2 = get_batch(custom, block_size=4, batch_size=6)
        assert torch.equal(y2[:, :-1], x2[:, 1:]), (
            "Each target window must overlap x shifted by 1 position."
        )
        for row_x, row_y in zip(x2.tolist(), y2.tolist()):
            start = custom.tolist().index(row_x[0])
            assert custom[start : start + 4].tolist() == row_x, "Window x must be a contiguous slice."
            assert custom[start + 1 : start + 5].tolist() == row_y, "Window y must be shifted by +1."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"get_batch validation failed: {exc}") from exc

    return "Great job! Autoregressive window batching produces properly shifted (x, y) tensors."
