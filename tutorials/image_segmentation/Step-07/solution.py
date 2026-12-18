import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.encoder = Encoder(channels=(in_channels, 64, 128, 256))
        self.decoder = Decoder(channels=(256, 128, 64))
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        decoded = self.decoder(features)
        logits = self.head(decoded)
        return logits

model = UNet(in_channels=3, num_classes=1)
test_input = torch.randn(1, 3, 64, 64)
output = model(test_input)
num_params = sum(p.numel() for p in model.parameters())

print(f"Input shape: {test_input.shape}")
print(f"Output shape: {output.shape}")
print(f"Total parameters: {num_params:,}")
