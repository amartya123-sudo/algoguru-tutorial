import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1),
        )
    def forward(self, x):
        return self.net(x)

model = TinyUNet()

dummy_imgs = torch.randn(8, 3, 64, 64)
dummy_masks = torch.randint(0, 2, (8, 1, 64, 64)).float()
train_loader = DataLoader(TensorDataset(dummy_imgs, dummy_masks), batch_size=4)

def dice_coefficient(pred, target, smooth=1e-6):
    pred_flat = torch.sigmoid(pred).view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

def dice_loss(pred, target, smooth=1e-6):
    return 1.0 - dice_coefficient(pred, target, smooth)

bce_fn = nn.BCEWithLogitsLoss()

def bce_dice_loss(pred, target):
    return bce_fn(pred, target) + dice_loss(pred, target)

{{USER_CODE}}
