import torch

def validate(namespace):
    dc = namespace.get("dice_coefficient")
    dl = namespace.get("dice_loss")
    bdl = namespace.get("bce_dice_loss")
    loss_val = namespace.get("loss_val")
    dice_val = namespace.get("dice_val")

    assert callable(dc), "dice_coefficient must be a function."
    assert callable(dl), "dice_loss must be a function."
    assert callable(bdl), "bce_dice_loss must be a function."
    assert isinstance(loss_val, torch.Tensor) and loss_val.item() > 0, "loss_val must be positive."
    assert isinstance(dice_val, torch.Tensor) and 0.0 <= dice_val.item() <= 1.0, "dice_val must be between 0 and 1."
    return "Awesome! Dice coefficient and combined loss function implemented."
