from __future__ import annotations

import torch
import torch.nn as nn


def exp1_freeze_layer() -> tuple[torch.Tensor | None, torch.Tensor | None]:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    for w in model[0].parameters():
        w.requires_grad = False

    x = torch.ones(2, 4)
    y = model(x)
    loss = y.sum()
    loss.backward()

    return model[0].weight.grad, model[1].weight.grad


def exp2_detach_effect() -> tuple[float, float]:
    w1 = torch.tensor(3.0, requires_grad=True)
    w2 = torch.tensor(3.0, requires_grad=True)
    a1, a2 = 2 * w1, 2 * w2
    b1, b2 = a1, a2.detach()
    loss1, loss2 = a1 * b1, a2 * b2
    loss1.backward()
    loss2.backward()

    grad_no_detach, grad_with_detach = w1.grad.item(), w2.grad.item()

    return grad_no_detach, grad_with_detach



def exp3_count_trainable_params(model: nn.Module) -> tuple[int, int, float]:
    total_params, trainable_params = 0, 0
    for name, p in model.named_parameters():
        n = p.numel()
        total_params += n

        if p.requires_grad:
            trainable_params += n

    if total_params > 0:
        ratio = (trainable_params / total_params) * 100
    else:
        ratio = 0.0

    return total_params, trainable_params, ratio


def run_tests() -> None:
    # 验收 1
    g1, g2 = exp1_freeze_layer()
    assert g1 is None, f"第 1 层已被冻结，梯度应为 None，但得到了 {g1}"
    assert g2 is not None and g2.shape == (1, 4), "第 2 层未冻结，应正常算出梯度"
    print("✅ Exp 1 PASS: requires_grad=False 成功冻结主干层，梯度为 None")

    # 验收 2
    g_no, g_yes = exp2_detach_effect()
    assert abs(g_no - 24.0) < 1e-5, f"不 detach 时导数应为 24.0，实际 {g_no}"
    assert abs(g_yes - 12.0) < 1e-5, f"加 detach 后导数应为 12.0，实际 {g_yes}"
    print(f"✅ Exp 2 PASS: 不 detach 梯度={g_no:.1f} (8w) vs 加 detach 梯度={g_yes:.1f} (4w，成功截断右支!)")

    # 验收 3：模拟 LoRA 场景——冻结大主干 (1000->1000)，只放开最后小头 (1000->4)
    demo_model = nn.Sequential(nn.Linear(1000, 1000), nn.Linear(1000, 4))
    for p in demo_model[0].parameters():
        p.requires_grad = False
    total, trainable, ratio = exp3_count_trainable_params(demo_model)
    assert total == 1_005_004 and trainable == 4_004, f"统计错误: total={total}, trainable={trainable}"
    print(f"✅ Exp 3 PASS: 总参数={total:,} | 可训练={trainable:,} | 占比={ratio:.2f}%")

    print("\n🎉 Autograd 与计算图 3 个核心微实验全部通关！")


if __name__ == "__main__":
    run_tests()