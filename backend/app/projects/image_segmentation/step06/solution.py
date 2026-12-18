import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, channels=(256, 128, 64)):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.upconvs.append(
                nn.ConvTranspose2d(channels[i], channels[i + 1], 2, stride=2)
            )
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))

    def forward(self, features):
        x = features[-1]
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            skip = features[-(i + 2)]
            x = torch.cat([x, skip], dim=1)
            x = self.blocks[i](x)
        return x

decoder = Decoder()
decoded = decoder(features)
print(f"Decoded output shape: {decoded.shape}")
