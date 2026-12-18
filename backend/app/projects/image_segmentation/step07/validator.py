import torch
import torch.nn as nn

def validate(namespace):
    unet_cls = namespace.get("UNet")
    model = namespace.get("model")
    output = namespace.get("output")
    num_params = namespace.get("num_params")

    assert unet_cls is not None and issubclass(unet_cls, nn.Module), "UNet must be an nn.Module."
    assert isinstance(output, torch.Tensor), "output must be a Tensor."
    assert output.shape == (1, 1, 64, 64), f"output shape must match spatial dims (1, 1, 64, 64), got {output.shape}."
    assert isinstance(num_params, int) and num_params > 1_000_000, "num_params must be positive and realistic."
    return "Superb! Complete U-Net architecture assembled."
