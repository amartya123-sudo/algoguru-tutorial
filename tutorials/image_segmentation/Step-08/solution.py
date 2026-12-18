import torch
import torch.nn as nn

def dice_coefficient(pred, target, smooth=1e-6):
    pred_flat = torch.sigmoid(pred).view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    return dice

def dice_loss(pred, target, smooth=1e-6):
    return 1.0 - dice_coefficient(pred, target, smooth)

bce_fn = nn.BCEWithLogitsLoss()

def bce_dice_loss(pred, target):
    return bce_fn(pred, target) + dice_loss(pred, target)

pred = torch.randn(1, 1, 64, 64)
target = torch.randint(0, 2, (1, 1, 64, 64)).float()
loss_val = bce_dice_loss(pred, target)
dice_val = dice_coefficient(pred, target)

print(f"BCE+Dice Loss: {loss_val.item():.4f}")
print(f"Dice Coefficient: {dice_val.item():.4f}")
