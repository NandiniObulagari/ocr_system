import os
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch


class EMNISTDataLoader:

    def __init__(self, data_dir="data", split="balanced", batch_size=64):
        self.data_dir = data_dir
        self.split = split
        self.batch_size = batch_size

        # FIXED TRANSFORM
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: torch.rot90(x, 1, [1, 2])),  # rotate
            transforms.Lambda(lambda x: torch.flip(x, [2]))           # flip
        ])

    def load_data(self):

        train_dataset = datasets.EMNIST(
            root=self.data_dir,
            split=self.split,
            train=True,
            download=True,
            transform=self.transform
        )

        test_dataset = datasets.EMNIST(
            root=self.data_dir,
            split=self.split,
            train=False,
            download=True,
            transform=self.transform
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=2
        )

        return train_loader, test_loader


if __name__ == "__main__":

    loader = EMNISTDataLoader()

    train_loader, test_loader = loader.load_data()

    print("Train batches:", len(train_loader))
    print("Test batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("Image shape:", images.shape)
    print("Labels shape:", labels.shape)