from __future__ import annotations

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class SyntheticShapeDataset(Dataset):
    """离线合成 4 类视觉图案数据集（红圆=0, 蓝方=1, 绿横条=2, 黄竖条=3），尺寸 3x64x64。"""

    def __init__(self, num_samples: int = 2000, seed: int = 42) -> None:
        self.num_samples = num_samples
        g = torch.Generator().manual_seed(seed)
        self.labels = torch.randint(0, 4, (num_samples,), generator=g)
        self.images = torch.randn(num_samples, 3, 64, 64, generator=g) * 0.25  # 轻微背景噪声

        for i in range(num_samples):
            y = int(self.labels[i])
            cx = int(torch.randint(16, 48, (1,), generator=g))
            cy = int(torch.randint(16, 48, (1,), generator=g))
            if y == 0:    # 类 0: 红色方块（R 通道高亮）
                self.images[i, 0, cy - 10 : cy + 10, cx - 10 : cx + 10] += 2.0
            elif y == 1:  # 类 1: 蓝色方块（B 通道高亮）
                self.images[i, 2, cy - 10 : cy + 10, cx - 10 : cx + 10] += 2.0
            elif y == 2:  # 类 2: 绿色横条（G 通道宽条）
                self.images[i, 1, cy - 4 : cy + 4, cx - 14 : cx + 14] += 2.0
            else:         # 类 3: 黄色竖条（R+G 通道竖条）
                self.images[i, 0, cy - 14 : cy + 14, cx - 4 : cx + 4] += 1.5
                self.images[i, 1, cy - 14 : cy + 14, cx - 4 : cx + 4] += 1.5

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        # 特征提取：输入 (B, 3, 64, 64) -> 经过 3 次 stride/MaxPool(2) 下采样 -> (B, 64, 8, 8)
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                                # -> (B, 16, 32, 32)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                                # -> (B, 32, 16, 16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                                # -> (B, 64, 8, 8)
        )
        # 全局平均池化把 (B, 64, 8, 8) 压成 (B, 64, 1, 1)，再接线性分类头
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)

        return self.classifier(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / total_samples



@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)
        total_loss +=loss.item() * images.size(0)
        correct += (preds == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, correct / total_samples

def main(epochs: int = 8, batch_size: int = 64, lr: float = 1e-3, resume: bool = True) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = SyntheticShapeDataset(num_samples=2400, seed=42)
    val_ds = SyntheticShapeDataset(num_samples=600, seed=100)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = SimpleCNN(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    ckpt_path = "checkpoints/train_single_last.pt"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    start_epoch = 1
    best_acc = 0.0

    if resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["best_acc"]

        print(f"从第{start_epoch}轮继续，之前的best_acc是:{best_acc}")

    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        if val_acc > best_acc:
            best_acc = val_acc

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc*100:.2f}% | best_acc={best_acc*100:.2f}%"
        )

        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_acc": best_acc}, ckpt_path)

    print(f"Done in {time.perf_counter() - t0:.2f}s | Best Val Acc: {best_acc*100:.2f}%")


if __name__ == "__main__":
    main(epochs=12, batch_size=64, lr=1e-3, resume=True)