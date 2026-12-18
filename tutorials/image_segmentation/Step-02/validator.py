import numpy as np

def validate(namespace):
    image = namespace.get("image")
    mask = namespace.get("mask")
    num_classes = namespace.get("num_classes")
    fg = namespace.get("foreground_pixels")
    bg = namespace.get("background_pixels")

    assert image is not None and isinstance(image, np.ndarray), "Create image as a numpy array."
    assert image.shape == (128, 128, 3), f"image shape must be (128, 128, 3), got {image.shape}."
    assert mask is not None and isinstance(mask, np.ndarray), "Create mask as a numpy array."
    assert mask.shape == (128, 128), f"mask shape must be (128, 128), got {mask.shape}."
    assert num_classes == 2, "num_classes must be 2 for binary segmentation."
    assert fg == 3600, f"foreground_pixels should be 60*60=3600, got {fg}."
    assert bg == (128 * 128 - 3600), "background_pixels count incorrect."
    return "Great! Binary segmentation mask created and verified."
