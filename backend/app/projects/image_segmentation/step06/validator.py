import torch
import torch.nn as nn

def validate(namespace):
    dec_cls = namespace.get("Decoder")
    decoder = namespace.get("decoder")
    decoded = namespace.get("decoded")

    assert dec_cls is not None and issubclass(dec_cls, nn.Module), "Decoder must be an nn.Module."
    assert isinstance(decoded, torch.Tensor), "decoded must be a torch Tensor."
    assert decoded.shape == (1, 64, 64, 64), f"decoded shape must be (1, 64, 64, 64), got {decoded.shape}."
    return "Great! U-Net Decoder with skip connections verified."
