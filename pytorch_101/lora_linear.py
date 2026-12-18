from __future__ import annotations

import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """纯 PyTorch 手写 30 行 LoRA 线性层：支持主权重冻结、前向旁路叠加、以及推理期无损权重合并。"""

    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merged = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # 你的代码写在这里
        for p in self.base.parameters():
            p.requires_grad = False

        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 你的代码写在这里
        if self.merged: return self.base(x)
        else: return self.base(x) + self.scaling * self.lora_B(self.lora_A(x))

    def merge_weights(self) -> None:
        # 你的代码写在这里
        if self.merged: return
        with torch.no_grad():
            delta_w = self.scaling * (self.lora_B.weight @ self.lora_A.weight)
            self.base.weight.data += delta_w
            self.merged = True


def run_tests() -> None:
    torch.manual_seed(42)
    in_dim, out_dim, r = 512, 512, 8
    base = nn.Linear(in_dim, out_dim)
    x = torch.randn(4, in_dim)

    # 记录未加 LoRA 前原始输出
    out_orig = base(x).detach().clone()

    # 包装成 LoRALinear
    lora = LoRALinear(base, r=r, alpha=16.0)

    # 验收 1：第 0 步 B=0，输出必须与原模型完全等价！
    out_step0 = lora(x)
    assert torch.allclose(out_step0, out_orig, atol=1e-6), "第 0 步输出应与原模型完全一致（检查 B 是否全零初始化）！"
    print("✅ Test 1 PASS: 第 0 步初始化零扰动（B=0 生效，输出与原模型完全一致）！")

    # 验收 2：冻结验证 + 梯度流向 + 参数量统计
    total_p = sum(p.numel() for p in lora.parameters())
    train_p = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    loss = (lora(x) ** 2).mean()
    loss.backward()
    assert lora.base.weight.grad is None, "主干层权重应该被冻结，梯度必须为 None！"
    assert lora.lora_A.weight.grad is not None and lora.lora_B.weight.grad is not None, "LoRA 旁路必须正常收到梯度！"
    print(f"✅ Test 2 PASS: 主干已冻结(grad=None)，梯度精准落入 A/B！可训练参数仅 {train_p:,}/{total_p:,} ({train_p/total_p*100:.2f}%)")

    # 模拟训练更新一步（让 A 和 B 都不再是 0）
    with torch.no_grad():
        lora.lora_A.weight += 0.1
        lora.lora_B.weight += 0.1

    out_before_merge = lora(x).detach().clone()
    assert not torch.allclose(out_before_merge, out_orig), "更新权重后输出应该发生变化！"

    # 验收 3：merge_weights() 合并前后数值完全等价（零误差推理加速！）
    lora.merge_weights()
    out_after_merge = lora(x).detach().clone()
    max_diff = (out_before_merge - out_after_merge).abs().max().item()
    assert torch.allclose(out_before_merge, out_after_merge, atol=1e-5), f"合并前后不一致！max_diff={max_diff}"
    # 验收 4：重复调用 merge_weights() 幂等保护（不会加两次！）
    lora.merge_weights()
    assert torch.allclose(out_before_merge, lora(x).detach(), atol=1e-5), "重复调用 merge_weights 导致权重被加了两次！"
    print(f"✅ Test 3 & 4 PASS: merge_weights() 无损合并成功 (max_diff={max_diff:.2e}) 且幂等防重！")
    print("\n🎉 PyTorch 内功 4（手写 LoRALinear）全部通关！明天上 LLaMA-Factory 微调心里彻底有底了！")


if __name__ == "__main__":
    run_tests()