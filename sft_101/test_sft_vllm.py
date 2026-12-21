from __future__ import annotations

import base64
import io
import json
from openai import OpenAI
from PIL import Image, ImageDraw

client = OpenAI(base_url="http://127.0.0.1:28409/v1", api_key="EMPTY", timeout=15.0)

# 3 张训练时绝对没出现过的全新坐标测试图！
CASES = [
    ("线在左 (应选 ArrowLeft)",  65, 245, "ArrowLeft"),
    ("线在右 (应选 ArrowRight)", 255, 75, "ArrowRight"),
    ("已对齐 (应选 ArrowUp)",   160, 162, "ArrowUp"),
]

passed = 0
for title, line_x, player_x, expected_key in CASES:
    img = Image.new("RGB", (320, 320), color=(20, 20, 30))
    draw = ImageDraw.Draw(img)
    draw.line((line_x, 0, line_x, 320), fill=(40, 220, 80), width=8)
    draw.rectangle((player_x - 16, 144, player_x + 16, 176), fill=(60, 140, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # 注意：故意不传 response_format，纯测微调后的原生 JSON 遵从度与视觉定位能力！
    resp = client.chat.completions.create(
        model="qwen25vl-3b-game-sft",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": "Look at the blue player square and the green line. Choose the best next action in JSON."},
                ],
            }
        ],
        max_tokens=96,
        temperature=0.0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    try:
        parsed = json.loads(raw)
        ok = parsed.get("key") == expected_key
    except Exception:
        ok = False
    passed += int(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {title}\n       模型原生输出: {raw}")

print(f"\n最终验收准确率: {passed} / {len(CASES)}")
