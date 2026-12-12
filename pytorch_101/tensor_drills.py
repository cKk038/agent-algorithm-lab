from __future__ import annotations

import torch


def drill_1_split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    【闯关 1｜MHA / GQA 必写第一行：多头维度切分】
    输入 x 形状: (B, L, D)，其中 D 能被 num_heads 整除，记 head_dim = D // num_heads。
    目标输出形状: (B, num_heads, L, head_dim)。
    """
    # TODO 1: 你的代码写在这里
    B, L, D = x.shape
    head_dim = D // num_heads
    x = x.view(B, L, num_heads, head_dim).transpose(1, 2)

    return x


def drill_2_grpo_group_advantage(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    【闯关 2｜GRPO 核心公式：带 keepdim 的广播标准化】
    输入 rewards 形状: (B, G) —— B 道题，每道题采样 G 条回答的得分。
    目标输出形状: (B, G) —— 对每一行（dim=1）分别减去该行均值，再除以 (该行标准差 + eps)。
    """
    # TODO 2: 你的代码写在这里
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, unbiased=False, keepdim=True)

    return (rewards - mean) / (std + eps)


def drill_3_causal_mask(scores: torch.Tensor) -> torch.Tensor:
    """
    【闯关 3｜自回归 LLM 必考：下三角因果掩码】
    输入 scores 形状: (B, H, L, L) —— 注意力打分矩阵。
    目标：把所有“未来位置”（即列号 > 行号的上三角区域）用 float('-inf') 覆盖，其余位置不变。
    """
    # TODO 3: 你的代码写在这里
    L = scores.size(-1)
    mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=scores.device), diagonal=1)

    return scores.masked_fill(mask, float("-inf"))


def drill_4_gather_action_logprobs(log_probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """
    【闯关 4｜PPO / DPO / GRPO 最易卡壳的一行：按动作下标精准提取概率】
    输入 log_probs 形状: (B, L, V) —— 每个位置对词表 V 个词的对数概率。
    输入 actions   形状: (B, L)    —— 每个位置实际选中的 token id（0 <= id < V）。
    目标输出形状: (B, L)           —— 取出每个位置真实选中那个动作的对数概率！
    """
    # TODO 4: 你的代码写在这里
    actions = actions.unsqueeze(-1)

    return log_probs.gather(dim=-1, index=actions).squeeze(-1)


def drill_5_masked_mean_loss(token_losses: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """
    【闯关 5｜verl 多轮 Agentic RL 核心：只对模型动作 Token 求精确平均 Loss】
    输入 token_losses 形状: (B, L) —— 每个位置的逐 token 损失。
    输入 loss_mask    形状: (B, L) —— 1.0 表示模型生成的动作 token，0.0 表示 Prompt/环境观测 token。
    目标输出: 0 维标量 Tensor —— 仅对 loss_mask == 1 的位置求平均（防止全 0 除零，用 .clamp_min(1.0)）。
    """
    # TODO 5: 你的代码写在这里
    return (token_losses * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)


def run_tests() -> None:
    # 测试 1
    x = torch.randn(2, 6, 16)
    y1 = drill_1_split_heads(x, num_heads=4)
    assert y1.shape == (2, 4, 6, 4), f"Drill 1 形状错: {y1.shape}"
    assert torch.allclose(y1[0, 1, 2], x[0, 2, 4:8]), "Drill 1 数值映射错（注意先 view 再 transpose）"
    print("✅ Drill 1 PASS: 多头维度切分 (B, L, D) -> (B, H, L, d)")

    # 测试 2
    r = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 10.0]])
    y2 = drill_2_grpo_group_advantage(r)
    assert y2.shape == (2, 4)
    assert torch.allclose(y2[0].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(y2[1], torch.zeros(4), atol=1e-5)
    print("✅ Drill 2 PASS: GRPO 组内相对优势广播标准化")

    # 测试 3
    s = torch.ones(2, 3, 4, 4)
    y3 = drill_3_causal_mask(s)
    assert torch.isinf(y3[0, 0, 0, 1]) and y3[0, 0, 0, 1] < 0
    assert y3[0, 0, 2, 1] == 1.0 and y3[0, 0, 2, 2] == 1.0
    print("✅ Drill 3 PASS: 下三角 Causal Mask 屏蔽未来 Token")

    # 测试 4
    lp = torch.tensor([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]])  # (1, 2, 3)
    act = torch.tensor([[2, 0]])                              # (1, 2)
    y4 = drill_4_gather_action_logprobs(lp, act)
    assert y4.shape == (1, 2)
    assert torch.allclose(y4, torch.tensor([[0.3, 0.4]]))
    print("✅ Drill 4 PASS: torch.gather 按动作下标提取对数概率")

    # 测试 5
    tl = torch.tensor([[10.0, 2.0, 4.0], [100.0, 6.0, 8.0]])
    m = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])      # 有效 token 值为 2,4,6,8 -> 平均 5.0
    y5 = drill_5_masked_mean_loss(tl, m)
    assert y5.ndim == 0 and torch.allclose(y5, torch.tensor(5.0))
    print("✅ Drill 5 PASS: 多轮 Agentic RL Token 级 Loss Masking")

    print("\n🎉 全部 5 道 PyTorch 核心张量闯关通过！")


if __name__ == "__main__":
    run_tests()