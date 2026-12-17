from __future__ import annotations

import torch
import torch.nn.functional as F


def stable_log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    TODO 1（4 行）：纯张量手写数值稳定版 log_softmax（禁止调用 F.log_softmax / torch.logsumexp！）：
    1. 求沿 dim 维的最大值（保持维度以便广播）：
       max_val = logits.max(dim=dim, keepdim=True).values
       （提示：tensor.max(dim=...) 会返回 (values, indices) 元组，必须取 .values！）
    2. 平移防溢出：shifted = logits - max_val
    3. 算对数指数和：log_sum_exp = torch.log(torch.exp(shifted).sum(dim=dim, keepdim=True))
    4. return shifted - log_sum_exp
    """
    # 你的代码写在这里
    max_val = logits.max(dim=dim, keepdim=True).values
    shifted = logits - max_val
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=dim, keepdims=True))

    return shifted - log_sum_exp


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    """
    TODO 2（6 行）：纯张量手写支持 Token 级 loss_mask 的交叉熵损失（禁止调用 F.cross_entropy！）：
    输入：
      - logits:    (B, L, V) 模型输出的原始打分
      - targets:   (B, L)    每个位置的真实 token id（long 整型）
      - loss_mask: (B, L)    1.0 表示模型生成动作 token，0.0 表示 Prompt/环境观测
    步骤：
      1. 调用上面的 log_probs = stable_log_softmax(logits, dim=-1)    # (B, L, V)
      2. 用 gather 精准取出每个位置真实答案 targets 对应的对数概率：
         target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # (B, L)
      3. 取负号得到每个位置的交叉熵损失：token_losses = -target_log_probs
      4. 乘上 loss_mask 并除以有效 token 数（用 .clamp_min(1.0) 防全 0 除零）：
         return (token_losses * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
    """
    # 你的代码写在这里
    log_probs = stable_log_softmax(logits, dim=-1)
    target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    token_losses = -target_log_probs

    return (token_losses * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)


def run_tests() -> None:
    torch.manual_seed(42)
    B, L, V = 4, 12, 50

    # 测试 1：极端大数值防溢出测试（直接 exp 会炸成 inf/NaN！）
    huge_logits = torch.randn(B, L, V) + 1000.0
    my_log_probs = stable_log_softmax(huge_logits, dim=-1)
    ref_log_probs = F.log_softmax(huge_logits, dim=-1)
    assert not torch.isnan(my_log_probs).any(), "出现了 NaN！检查是否减了最大值"
    assert torch.allclose(my_log_probs, ref_log_probs, atol=1e-5), "与官方 F.log_softmax 数值不一致！"
    print("✅ Test 1 PASS: 极端大数 (+1000.0) 数值稳定 log_softmax 与官方完全一致！")

    # 测试 2：与 PyTorch 官方 F.cross_entropy(ignore_index=-100) 逐位对账！
    logits = torch.randn(B, L, V, requires_grad=True)
    targets = torch.randint(0, V, (B, L))
    # 前 5 个 token 是 Prompt/Env(0)，后 7 个 token 是 Agent 动作(1)
    loss_mask = torch.zeros(B, L)
    loss_mask[:, 5:] = 1.0

    my_loss = masked_cross_entropy(logits, targets, loss_mask)

    # 官方做法：把 mask==0 的位置替换成 -100，让 ignore_index=-100 自动跳过
    ref_targets = targets.clone()
    ref_targets[loss_mask == 0] = -100
    ref_loss = F.cross_entropy(logits.view(-1, V), ref_targets.view(-1), ignore_index=-100)

    assert torch.allclose(my_loss, ref_loss, atol=1e-5), f"loss 不一致: {my_loss.item()} vs {ref_loss.item()}"
    # 验证梯度也能正常反向传播！
    my_loss.backward()
    assert logits.grad is not None and not torch.isnan(logits.grad).any()
    print(f"✅ Test 2 PASS: 手写 masked_cross_entropy ({my_loss.item():.6f}) == 官方 F.cross_entropy ({ref_loss.item():.6f})！")

    # 测试 3：全 0 掩码边界防除零（多轮 RL 里偶发空动作时极其关键！）
    zero_mask = torch.zeros(B, L)
    zero_loss = masked_cross_entropy(logits.detach(), targets, zero_mask)
    assert zero_loss.item() == 0.0 and not torch.isnan(zero_loss), f"全 0 掩码应返回 0.0，实际 {zero_loss}"
    print("✅ Test 3 PASS: 全 0 loss_mask 防除零边界安全通过！")
    print("\n🎉 PyTorch 内功 3 全部通关！你已经亲手写出 SFT & Agentic RL 最核心的底层 Loss！")


if __name__ == "__main__":
    run_tests()