import torch
import torch.nn as nn


def validate(namespace):
    train_mini_gpt = namespace.get("train_mini_gpt")
    get_cosine_lr = namespace.get("get_cosine_lr")
    assert callable(train_mini_gpt), "Define a function named 'train_mini_gpt'."

    try:
        if callable(get_cosine_lr):
            lr_start = get_cosine_lr(0, total_steps=80, max_lr=5e-3, min_lr=5e-4, warmup_steps=10)
            lr_peak = get_cosine_lr(10, total_steps=80, max_lr=5e-3, min_lr=5e-4, warmup_steps=10)
            lr_end = get_cosine_lr(80, total_steps=80, max_lr=5e-3, min_lr=5e-4, warmup_steps=10)
            assert lr_start < lr_peak, "Warmup LR at step 0 must be lower than peak LR."
            assert abs(lr_peak - 5e-3) < 1e-6, "LR right after warmup must equal max_lr."
            assert abs(lr_end - 5e-4) < 1e-6, "Final cosine LR must decay to min_lr."

        result = train_mini_gpt(steps=60, batch_size=16, block_size=32, d_model=64, n_heads=4, n_layers=2)
        assert isinstance(result, dict), "train_mini_gpt must return a dictionary."
        loss_history = result.get("loss_history", [])
        assert len(loss_history) == 60, f"Expected 60 logged losses, got {len(loss_history)}."
        assert isinstance(result.get("model"), nn.Module), "Result must contain trained 'model' nn.Module."
        assert result["final_loss"] < result["initial_loss"], (
            f"Expected final_loss ({result['final_loss']:.4f}) < initial_loss ({result['initial_loss']:.4f})."
        )
        early_avg = sum(loss_history[:10]) / 10.0
        late_avg = sum(loss_history[-10:]) / 10.0
        assert late_avg < early_avg - 0.3, (
            f"Expected substantial training loss drop, got early={early_avg:.4f}, late={late_avg:.4f}."
        )
        lr_history = result.get("lr_history", [])
        if lr_history:
            assert max(lr_history) > lr_history[-1], (
                "lr_history must reflect cosine learning rate decay toward the end of training."
            )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Training loop validation failed: {exc}") from exc

    return "Awesome! Cosine LR warmup/decay and gradient clipping trained MiniGPT cleanly."
