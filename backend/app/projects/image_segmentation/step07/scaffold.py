import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.conv(x)

class Encoder(nn.Module):
    def __init__(self, channels=(3, 64, 128, 256)):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        for i in range(len(channels) - 1):
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))
    def forward(self, x):
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
            x = self.pool(x)
        return features

class Decoder(nn.Module):
    def __init__(self, channels=(256, 128, 64)):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.upconvs.append(nn.ConvTranspose2d(channels[i], channels[i + 1], 2, stride=2))
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))
    def forward(self, features):
        x = features[-1]
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            skip = features[-(i + 2)]
            x = torch.cat([x, skip], dim=1)
            x = self.blocks[i](x)
        return x

test_input = torch.randn(1, 3, 64, 64)

{{USER_CODE}}
