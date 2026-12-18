import torch
from torch.utils.data import Dataset

class SyntheticSegDataset(Dataset):
    def __init__(self, num_samples=100, img_size=64):
        self.num_samples = num_samples
        self.img_size = img_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        image = torch.randn(3, self.img_size, self.img_size)
        mask = torch.zeros(1, self.img_size, self.img_size)
        cx, cy, r = self.img_size // 2, self.img_size // 2, self.img_size // 4
        y, x = torch.meshgrid(
            torch.arange(self.img_size),
            torch.arange(self.img_size),
            indexing="ij",
        )
        circle = ((x - cx) ** 2 + (y - cy) ** 2) <= r ** 2
        mask[0][circle] = 1.0
        return image, mask

dataset = SyntheticSegDataset(num_samples=200, img_size=64)
sample_image, sample_mask = dataset[0]

print(f"Dataset length: {len(dataset)}")
print(f"Image shape: {sample_image.shape}")
print(f"Mask shape: {sample_mask.shape}")
