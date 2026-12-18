import torch
from torch.utils.data import Dataset

class SyntheticSegDataset(Dataset):
    def __init__(self, num_samples=200, img_size=64):
        self.num_samples = num_samples
        self.img_size = img_size
    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        image = torch.randn(3, self.img_size, self.img_size)
        mask = torch.zeros(1, self.img_size, self.img_size)
        return image, mask

dataset = SyntheticSegDataset(num_samples=200, img_size=64)

{{USER_CODE}}
