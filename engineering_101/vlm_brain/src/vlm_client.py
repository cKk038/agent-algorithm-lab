from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from openai import OpenAI
from PIL import Image
from src.config import ActionDecision, AgentConfig


@dataclass
class VLMResponse:
    """封装 VLM 单次调用的完整产物：强类型决策 + 延迟 + Token 统计 + 异常信息。"""
    decision: ActionDecision
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ok: bool = True
    error: str = ""


class VLMClient:
    """只负责一件事：预处理图片 + 调 vLLM 受限解码 + 返回强类型 VLMResponse。"""

    def __init__(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self.client = OpenAI(
            base_url=cfg.vllm_base_url,
            api_key="EMPTY",
            timeout=cfg.timeout_s,
        )
        # 提前缓存好受限解码的 response_format 字典，不用每帧重复生成
        self.response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "action_decision",
                "schema": ActionDecision.model_json_schema(),
                "strict": True,
            },
        }

    def preprocess_image(self, jpeg_bytes: bytes) -> str:
        """
        TODO 1（约 6~8 行）：
        将原始游戏帧 JPEG 字节等比缩放到最长边 <= self.cfg.image_max_side，再编码为 base64 字符串：
        1. 用 Image.open(io.BytesIO(jpeg_bytes)).convert("RGB") 打开图片得到 img；
        2. 调用 img.thumbnail((self.cfg.image_max_side, self.cfg.image_max_side))
           （提示：PIL 的 thumbnail 是【原地等比缩放】，保证宽高都不超过 448 且绝不变形！）；
        3. 开一个内存缓冲区 buf = io.BytesIO()，调用 img.save(buf, format="JPEG", quality=self.cfg.jpeg_quality)；
        4. return base64.b64encode(buf.getvalue()).decode("utf-8")。
        """
        # 你的代码写在这里
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        img.thumbnail((self.cfg.image_max_side, self.cfg.image_max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.cfg.jpeg_quality)

        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def decide(self, jpeg_bytes: bytes, description: str, controls: str) -> VLMResponse:
        """
        TODO 2（约 12 行）：
        完成一次完整的 VLM 受限解码决策，带计时与异常兜底：
        1. 记录开始时间 t0 = time.perf_counter()；
        2. 调用 b64_img = self.preprocess_image(jpeg_bytes)；
        3. 拼装 system_prompt（静态前置，利好后续 KV Cache 复用！）与 user_prompt（含 description 和 controls）；
        4. 在 try 块里调用 self.client.chat.completions.create(...)：
           - model=self.cfg.model_name
           - messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": [图片, 文本]}]
           - response_format=self.response_format
           - max_tokens=self.cfg.max_tokens, temperature=self.cfg.temperature
           取出 raw = resp.choices[0].message.content or ""，
           用 decision = ActionDecision.model_validate_json(raw) 解析，
           提取 prompt_tokens / completion_tokens（防 resp.usage 为 None），
           返回 VLMResponse(decision=decision, latency_ms=..., prompt_tokens=..., completion_tokens=..., ok=True)
        5. 在 except Exception as e 块里：
           构造兜底动作 fallback = ActionDecision(action_type="wait", reason="fallback")，
           返回 VLMResponse(decision=fallback, latency_ms=..., ok=False, error=f"{type(e).__name__}: {e}")。
        """
        # 你的代码写在这里
        t0 = time.perf_counter()
        b64_img = self.preprocess_image(jpeg_bytes)
        system_prompts = (
            "You are a fast real-time game-playing agent. "
            "Look at the current game frame and choose ONE best next action.\n"
            "Rules:\n"
            "- If pressing a keyboard key, set action_type='key' and choose key from allowed keys.\n"
            "- If clicking the screen (e.g. a Play button or target), set action_type='click' "
            "and set x_pct, y_pct in [0, 100] (0=left/top, 50=center, 100=right/bottom).\n"
            "- If waiting is best, set action_type='wait'.\n"
            "- Keep reason very short (under 10 words)."
        )

        user_prompt = (
            f"Game Goal: {description}\n"
            f"Controls: {controls}\n"
            "Decide the next action now."
        )

        messages = [
            {
                "role": "system",
                "content": system_prompts,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_img}",
                        },
                    },
                    {
                        "type": "text",
                        "text": user_prompt
                    },
                ],
            },
        ]

        try:
            resp = self.client.chat.completions.create(
                model=self.cfg.model_name,
                messages=messages,
                response_format=self.response_format,
                max_tokens=self.cfg.max_tokens,
                temperature=self.cfg.temperature,
                )
            raw = resp.choices[0].message.content or ""
            decision = ActionDecision.model_validate_json(raw)

            latency_ms = (time.perf_counter() - t0) * 1000
            prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
            completion_tokens = resp.usage.completion_tokens if resp.usage else 0

            return VLMResponse(decision=decision, latency_ms=latency_ms, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, ok=True)

        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            return VLMResponse(decision=ActionDecision(action_type="wait", reason="fallback"), latency_ms=latency_ms, ok=False, error=f"{type(e).__name__}:{e}")


    def warmup(self) -> float:
        """在游戏倒计时开始前发 1 张纯黑小图预热模型，消灭 8.5 秒冷启动！"""
        dummy = Image.new("RGB", (64, 64), color=(0, 0, 0))
        buf = io.BytesIO()
        dummy.save(buf, format="JPEG")
        res = self.decide(buf.getvalue(), description="warmup", controls="none")
        return res.latency_ms


if __name__ == "__main__":
    # 独立单元测试！无需启动任何游戏浏览器，3 秒验证 VLM 大脑模块！
    cfg = AgentConfig()
    vlm = VLMClient(cfg)
    print(f"Warmup latency: {vlm.warmup():.1f} ms")

    test_img = Image.new("RGB", (1600, 1000), color=(20, 20, 30))
    buf = io.BytesIO()
    test_img.save(buf, format="JPEG")
    res = vlm.decide(
        buf.getvalue(),
        description="Stay on the green line and avoid orange squares.",
        controls="Use Arrow keys to steer, Space to start.",
    )
    print(f"OK={res.ok} | latency={res.latency_ms:.1f}ms | tokens={res.prompt_tokens}+{res.completion_tokens}")
    print(f"Decision: {res.decision}")
    if not res.ok:
        print(f"Error: {res.error}")