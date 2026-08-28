import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class AugmentedDataset(Dataset):
    """
    Wrap a TensorDataset (28x28 grayscale tensors) and apply
    light augmentation that mirrors real-world handwriting variation:
        - small affine: rotate, translate, scale, shear
        - random erasing (occlusion robustness)
    """

    def __init__(self, base_dataset, train=True):
        self.base = base_dataset
        self.train = train

        if train:
            self.aug = transforms.Compose([
                transforms.RandomAffine(
                    degrees=10,
                    translate=(0.1, 0.1),
                    scale=(0.9, 1.1),
                    shear=10,
                    fill=0,
                ),
                transforms.RandomErasing(
                    p=0.15, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0
                ),
            ])
        else:
            self.aug = None

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        if self.aug is not None:
            img = self.aug(img)
        return img, label


def make_loaders(train_ds, val_ds, batch_size=128, num_workers=0):
    train_loader = DataLoader(
        AugmentedDataset(train_ds, train=True),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        AugmentedDataset(val_ds, train=False),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def train_model(model, train_loader, val_loader, model_name,
                epochs=15, lr=1e-3, weight_decay=1e-4,
                label_smoothing=0.05, save_dir=None):
    """
    Train a classification model on EMNIST.

    - Adam + CosineAnnealingLR scheduler
    - Label smoothing for better calibration
    - Saves best-val checkpoint and full epoch history.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if save_dir is None:
        save_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)
    best_val_acc = 0.0

    train_losses, train_accs, val_accs, val_losses, lrs = [], [], [], [], []

    for epoch in range(epochs):
        # ---- TRAIN ----
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # ---- VAL ----
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                v_loss += criterion(outputs, labels).item() * labels.size(0)
                _, predicted = torch.max(outputs, 1)
                v_total += labels.size(0)
                v_correct += (predicted == labels).sum().item()

        val_loss = v_loss / v_total
        val_acc = 100.0 * v_correct / v_total

        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        lrs.append(cur_lr)

        print(
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"lr={cur_lr:.5f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = os.path.join(save_dir, f"{model_name}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  [BEST] saved {ckpt_path} (val_acc={val_acc:.2f}%)")

    history = pd.DataFrame({
        "epoch": list(range(1, epochs + 1)),
        "lr": lrs,
        "train_loss": train_losses,
        "train_accuracy": train_accs,
        "val_loss": val_losses,
        "val_accuracy": val_accs,
    })
    hist_path = os.path.join(save_dir, f"{model_name}_training_history.csv")
    history.to_csv(hist_path, index=False)

    print(f"\n[OK] Best val acc: {best_val_acc:.2f}%")
    print(f"[OK] History saved: {hist_path}\n")
    return best_val_acc