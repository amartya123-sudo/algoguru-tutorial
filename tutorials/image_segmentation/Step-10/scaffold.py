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
val_loader = DataLoader(TensorDataset(dummy_imgs, dummy_masks), batch_size=4)

{{USER_CODE}}
