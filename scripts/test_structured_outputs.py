from __future__ import annotations

import asyncio
import base64
import io
import time
from typing import Literal
from openai import AsyncOpenAI
from PIL import Image, ImageDraw
from pydantic import  BaseModel, Field, ValidationError

class StructuredAction(BaseModel):
    """严格扁平化动作 Schema：100% 规则均可直接由 JSON Schema 表达并交给 XGrammar 锁死。"""
    action: Literal["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"]
    duration_ms: int = Field(ge=50, le=1000, description="按键持续毫秒数")
    confidence: float = Field(ge=0.0, le=1.0, description="决策置信度")
    reason: str = Field(min_length=1, max_length=80, description="简短决策理由")

def make_dummy_frame_b64() -> str:
    img = Image.new("RGB", (320, 320), color=(20, 20, 30))
    draw = ImageDraw.Draw(img)
    draw.line((160, 0, 160, 320), fill=(40, 220, 80), width=6)
    draw.rectangle((140, 140, 180, 180), fill=(60, 140, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

async def run_one_test(
        client: AsyncOpenAI,
        b64_img: str,
        response_format: dict,
        sem: asyncio.Semaphore,
        idx: int,
) -> tuple[bool, str]:
    
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model="Qwen/Qwen2.5-VL-3B-Instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            {"type": "text", "text": "根据画面决定下一步游戏操作"},
                        ],
                    }
                ],
                response_format=response_format,
                max_tokens=128,
                temperature=0.7,
            )
            raw = resp.choices[0].message.content or ""
            action = StructuredAction.model_validate_json(raw)

            return True, raw
        except (ValidationError, Exception) as e:
            return False, f"req#{idx} failed: {type(e).__name__}: {e}"

async def main(total_runs: int = 50, concurrency: int = 8) -> None:
    b64_img = make_dummy_frame_b64()
    sem = asyncio.Semaphore(concurrency)

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_action",
            "schema": StructuredAction.model_json_schema(),
            "strict": True,
        },
    }

    t0 = time.perf_counter()
    async with AsyncOpenAI(base_url="http://127.0.0.1:28409/v1", api_key="EMPTY") as client:
        tasks = [
            run_one_test(client, b64_img, response_format, sem, i)
            for i in range(total_runs)
        ]

        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0

        ok_msgs = [msg for ok, msg in results if ok]
        fail_msgs = [msg for ok, msg in results if not ok]

        print(
            f"总耗时: {elapsed:.2f}s | 通过率: {len(ok_msgs)} / {total_runs} ({len(ok_msgs) / total_runs * 100:.1f}%)")
        if ok_msgs:
            print("第 1 条合法 JSON 样本:\n", ok_msgs[0])
        if fail_msgs:
            print("前 3 条失败报错:")
            for err in fail_msgs[:3]:
                print(" ", err)


if __name__ == "__main__":
    asyncio.run(main(total_runs=50, concurrency=8))