import numpy as np

image = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)

mask = np.zeros((128, 128), dtype=np.uint8)
mask[30:90, 30:90] = 1

num_classes = len(np.unique(mask))
foreground_pixels = int(np.sum(mask == 1))
background_pixels = int(np.sum(mask == 0))

print(f"Image shape: {image.shape}")
print(f"Mask shape: {mask.shape}")
print(f"Number of classes: {num_classes}")
print(f"Foreground pixels: {foreground_pixels}")
print(f"Background pixels: {background_pixels}")
