from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from pydantic import BaseModel, Field, field_validator


@dataclass(frozen=True)
class AgentConfig:
    """集中管理全部可调超参，彻底消灭代码里的硬编码！（frozen=True 防止运行中意外篡改）"""
    vllm_base_url: str = "http://127.0.0.1:28409/v1"
    model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    image_max_side: int = 448  # 把 1600x1000 大图等比缩到最长边 448px，视觉 Token 直降 4~6 倍！
    jpeg_quality: int = 80
    timeout_s: float = 8.0
    max_tokens: int = 96
    temperature: float = 0.0
    default_duration_ms: int = 200


class ActionDecision(BaseModel):
    """VLM 每次决策的统一强类型输出协议（兼容键盘 + 鼠标点击 + 等待）。"""
    action_type: Literal["key", "click", "wait"]
    key: Literal[
        "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
        "Space", "Enter", "w", "a", "s", "d", "q", "e", "r", "None"
    ] = "None"
    # 用 0~100 百分比整数表示点击位置，避免不同游戏分辨率 (640x640 vs 1600x900) 坐标混乱
    x_pct: int = Field(default=50, description="点击横坐标百分比 0~100")
    y_pct: int = Field(default=50, description="点击纵坐标百分比 0~100")
    duration_ms: int = Field(default=200, description="按键持续毫秒数 50~600")
    reason: str = Field(default="", description="一句话简短理由")

    # 落地昨天亲手踩出的经验：对数值字段自动 clamp 截断，100% 免疫 XGrammar 边界越界！
    @field_validator("x_pct", "y_pct", mode="before")
    @classmethod
    def clamp_pct(cls, v: object) -> int:
        try:
            return max(0, min(100, int(float(v))))
        except Exception:
            return 50

    @field_validator("duration_ms", mode="before")
    @classmethod
    def clamp_duration(cls, v: object) -> int:
        try:
            return max(50, min(600, int(float(v))))
        except Exception:
            return 200

