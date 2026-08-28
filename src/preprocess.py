import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset, random_split

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SRC_DIR)


class EMNISTPreprocessor:

    def __init__(self,
                 data_dir=None,
                 save_dir=None,
                 split="balanced"):
        if data_dir is None:
            data_dir = os.path.join(_PROJECT_DIR, "data", "raw")
        if save_dir is None:
            save_dir = os.path.join(_SRC_DIR, "data", "processed")

        self.data_dir = data_dir
        self.save_dir = save_dir
        self.split = split

        os.makedirs(self.save_dir, exist_ok=True)


        self.transform = transforms.ToTensor()

    # -------------------------
    # Fix EMNIST rotation
    # -------------------------
    def fix_rotation(self, image):

        image = torch.rot90(image, 1, [1, 2])
        image = torch.flip(image, [2])

        return image

    # -------------------------
    # Process dataset
    # -------------------------
    def process_dataset(self):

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

        train_images = []
        train_labels = []

        print("Processing training data...")

        for img, label in train_dataset:
            img = self.fix_rotation(img)
            train_images.append(img)
            train_labels.append(label)

        test_images = []
        test_labels = []

        print("Processing test data...")

        for img, label in test_dataset:
            img = self.fix_rotation(img)
            test_images.append(img)
            test_labels.append(label)

        train_images = torch.stack(train_images)
        train_labels = torch.tensor(train_labels)

        test_images = torch.stack(test_images)
        test_labels = torch.tensor(test_labels)

        # -------------------------
        # Create TensorDataset
        # -------------------------

        full_train_dataset = TensorDataset(train_images, train_labels)

        train_size = int(0.9 * len(full_train_dataset))
        val_size = len(full_train_dataset) - train_size

        train_dataset, val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size]
        )

        test_dataset = TensorDataset(test_images, test_labels)

        # -------------------------
        # Save datasets
        # -------------------------

        torch.save(train_dataset, os.path.join(self.save_dir, "train.pt"))
        torch.save(val_dataset, os.path.join(self.save_dir, "val.pt"))
        torch.save(test_dataset, os.path.join(self.save_dir, "test.pt"))

        print("✅ Preprocessing Completed")
        print(f"Train samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Test samples: {len(test_dataset)}")