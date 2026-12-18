import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def validate(namespace):
    assert "torch" in namespace, "Import torch."
    assert namespace.get("nn") is nn, "Import torch.nn as nn."
    assert namespace.get("np") is np, "Import numpy as np."
    assert namespace.get("Image") is Image, "Import Image from PIL."
    assert namespace.get("plt") is plt, "Import matplotlib.pyplot as plt."
    return "Excellent! Segmentation libraries imported successfully."
