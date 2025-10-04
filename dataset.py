import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random


class SyntheticShapesDataset(Dataset):
    """Very small synthetic dataset: images with a single square or circle.
    Useful to show transforms, batching, and supervised labels.
    """

    def __init__(self, length=1000, image_size=32, transform=None):
        self.length = length
        self.image_size = image_size
        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
        ])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        import numpy as np
        img = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        label = random.randint(0, 1)  # 0=square, 1=circle

        if label == 0:
            # draw filled square
            s = self.image_size // 4
            start = self.image_size // 2 - s // 2
            img[start:start+s, start:start+s] = 255
        else:
            # draw filled circle
            rr, cc = np.ogrid[: self.image_size, : self.image_size]
            center = self.image_size / 2
            mask = (rr - center) ** 2 + (cc - center) ** 2 <= (self.image_size // 4) ** 2
            img[mask] = 255

        pil = transforms.functional.to_pil_image(img)
        if self.transform:
            pil = self.transform(pil)

        return pil, torch.tensor(label, dtype=torch.long)


def get_dataloaders(batch_size=64):
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    train = SyntheticShapesDataset(length=800, image_size=32, transform=transform)
    val = SyntheticShapesDataset(length=200, image_size=32, transform=transform)

    from torch.utils.data import DataLoader

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
