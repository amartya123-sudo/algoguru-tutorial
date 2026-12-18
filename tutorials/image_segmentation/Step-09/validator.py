def validate(namespace):
    opt = namespace.get("optimizer")
    epochs = namespace.get("num_epochs")
    losses = namespace.get("train_losses")

    assert opt is not None, "Create optimizer using torch.optim.Adam."
    assert epochs is not None and epochs >= 1, "num_epochs must be at least 1."
    assert isinstance(losses, list) and len(losses) == epochs, "train_losses must record loss per epoch."
    assert all(isinstance(l, (int, float)) for l in losses), "Each loss entry must be numeric."
    return "Great! U-Net training loop executed successfully."
