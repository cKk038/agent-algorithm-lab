from __future__ import annotations

import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class HeavyShapeDataset(Dataset):
    """稍重一点的 4 分类合成图像数据集 (3x128x128)，方便观察真实的单卡 vs 双卡加速比。"""

    def __init__(self, num_samples: int = 4096, seed: int = 42) -> None:
        self.num_samples = num_samples
        g = torch.Generator().manual_seed(seed)
        self.labels = torch.randint(0, 4, (num_samples,), generator=g)
        self.images = torch.randn(num_samples, 3, 128, 128, generator=g) * 0.25
        for i in range(num_samples):
            y = int(self.labels[i])
            if y == 0:
                self.images[i, 0, 44:84, 44:84] += 1.5
            elif y == 1:
                self.images[i, 2, 44:84, 44:84] += 1.5
            elif y == 2:
                self.images[i, 1, 56:72, 32:96] += 1.5
            else:
                self.images[i, 0, 32:96, 56:72] += 1.2
                self.images[i, 1, 32:96, 56:72] += 1.2

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


class WiderCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(start_dim=1),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    accum_steps: int = 2,
) -> float:
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0
    total_samples = 0
    num_batches = len(loader)

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images)
            raw_loss = criterion(logits, labels)
        loss = raw_loss / accum_steps
        loss.backward()
        if (step + 1) % accum_steps == 0 or (step + 1) == num_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += raw_loss.item() * images.size(0)
        total_samples += images.size(0)

    return total_loss / total_samples


def main(epochs: int = 6, micro_batch_size: int = 64, accum_steps: int = 2) -> None:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    train_ds = HeavyShapeDataset(num_samples=4096, seed=42)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(train_ds, batch_size=micro_batch_size, sampler=train_sampler, shuffle=False, num_workers=2, pin_memory=True)
    model = WiderCNN(num_classes=4).to(device)
    model = DDP(model, device_ids=[local_rank])

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_sampler.set_epoch(epoch)
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, accum_steps=accum_steps)
        if rank == 0:
            print(f"[World={world_size}] Epoch{epoch:02d}/{epochs} | train_loss={train_loss:.4f} | peak_mem={torch.cuda.max_memory_allocated(device)/1024**2:.1f} MB")

    torch.cuda.synchronize()
    if rank == 0:
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.module.state_dict(), "checkpoints/train_ddp_final.pt")
        print(f"总耗时：{time.perf_counter() - t0:.2f} s")

    dist.destroy_process_group()


if __name__ == "__main__":
    main(epochs=6, micro_batch_size=64, accum_steps=2)