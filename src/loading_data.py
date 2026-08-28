import os
import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(_THIS_DIR, "data", "processed")


def load_raw_datasets():
    """Load the preprocessed (already orientation-fixed) TensorDatasets."""
    train_ds = torch.load(os.path.join(PROCESSED_DIR, "train.pt"), weights_only=False)
    val_ds = torch.load(os.path.join(PROCESSED_DIR, "val.pt"), weights_only=False)
    test_ds = torch.load(os.path.join(PROCESSED_DIR, "test.pt"), weights_only=False)
    return train_ds, val_ds, test_ds


def load_datasets(batch_size=128, num_workers=0):
    """Backward-compatible loader that returns plain DataLoaders (no aug)."""
    train_ds, val_ds, test_ds = load_raw_datasets()
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader