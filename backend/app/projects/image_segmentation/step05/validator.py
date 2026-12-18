import torch
import torch.nn as nn

def validate(namespace):
    cb = namespace.get("ConvBlock")
    enc_cls = namespace.get("Encoder")
    encoder = namespace.get("encoder")
    features = namespace.get("features")

    assert cb is not None and issubclass(cb, nn.Module), "ConvBlock must be an nn.Module."
    assert enc_cls is not None and issubclass(enc_cls, nn.Module), "Encoder must be an nn.Module."
    assert isinstance(features, list) and len(features) == 3, "features must be a list of 3 feature maps."
    assert features[0].shape == (1, 64, 64, 64), f"Level 0 feature shape must be (1, 64, 64, 64), got {features[0].shape}."
    assert features[1].shape == (1, 128, 32, 32), f"Level 1 feature shape must be (1, 128, 32, 32), got {features[1].shape}."
    assert features[2].shape == (1, 256, 16, 16), f"Level 2 feature shape must be (1, 256, 16, 16), got {features[2].shape}."
    return "Excellent! U-Net Encoder constructed successfully."
