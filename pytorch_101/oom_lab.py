from __future__ import annotations

import torch
import torch.nn as nn


def build_heavy_model(device: torch.device) -> nn.Module:
    """一个高分辨率卷积网络，大Batch时中间激活值极吃缓存"""
    return nn.Sequential(
        nn.Conv2d(3, 128, 3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(start_dim=1),
        nn.Linear(128, 4),
    ).to(device)


def run_step(
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        total_batch_size: int,
        micro_batch_size: int,
) -> float:
    assert total_batch_size % micro_batch_size == 0
    accum_steps = total_batch_size // micro_batch_size

    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)

    for _ in range (accum_steps):
        x = torch.randn(micro_batch_size, 3, 256, 256, device=device)
        y = torch.randint(0, 4, (micro_batch_size, ), device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = criterion(logits, y) / accum_steps

        loss.backward()

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return peak_gb


def main() -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.25, device)
    model = build_heavy_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    target_batch = 512

    # 实验 A：直接一把硬塞 micro_batch_size=512，故意触发真实 CUDA OOM！
    print(f"=== 实验 A：硬塞 micro_batch={target_batch}（预期触发 OOM）===")
    try:
        peak = run_step(model, criterion, optimizer, device, total_batch_size=target_batch, micro_batch_size=target_batch)
        print(f"居然没炸？峰值显存: {peak:.2f} GB（如果没炸把 target_batch 改成 1024 再试）")
    except torch.OutOfMemoryError as e:
        print(f"💥 成功捕获真实 CUDA OOM！报错摘要：{str(e).splitlines()[0]}")

        # 触发 OOM 后立刻清理残留梯度并归还缓存池显存：
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    # 实验 B：拆成 micro_batch_size=32 × accum_steps=16（等效总 Batch 仍是 512！）
    print(f"\n=== 实验 B：改用 micro_batch=32 + 梯度累积 16 步（等效总 Batch={target_batch}）===")
    peak = run_step(model, criterion, optimizer, device, total_batch_size=target_batch, micro_batch_size=32)
    print(f"✅ 优雅化解 OOM！等效 Batch={target_batch} 成功跑通，峰值显存仅需: {peak:.2f} GB！")

if __name__ == "__main__":
    main()
