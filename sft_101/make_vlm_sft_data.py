from __future__ import annotations

import json
import random
from pathlib import Path
from PIL import Image, ImageDraw

DATA_DIR = Path("/data1/lck/personal/projects/sft-lab/data")
IMG_DIR = DATA_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)
samples = []

for i in range(120):
    img = Image.new("RGB", (320, 320), color=(20, 20, 30))
    draw = ImageDraw.Draw(img)

    # 随机生成绿色目标线横坐标 line_x 与玩家蓝方块横坐标 player_x
    mode = i % 3  # 0=线在左, 1=线在右, 2=线在正中
    if mode == 0:
        line_x = random.randint(50, 120)
        player_x = random.randint(180, 260)
        key, reason = "ArrowLeft", "green line is on the left"
    elif mode == 1:
        line_x = random.randint(200, 270)
        player_x = random.randint(60, 140)
        key, reason = "ArrowRight", "green line is on the right"
    else:
        line_x = random.randint(120, 200)
        player_x = line_x + random.randint(-8, 8)
        key, reason = "ArrowUp", "already aligned with green line"

    # 画绿色竖线 + 蓝色玩家方块
    draw.line((line_x, 0, line_x, 320), fill=(40, 220, 80), width=8)
    draw.rectangle((player_x - 16, 144, player_x + 16, 176), fill=(60, 140, 255))

    img_path = IMG_DIR / f"sample_{i:03d}.jpg"
    img.save(img_path, format="JPEG", quality=85)

    answer_json = json.dumps(
        {"action_type": "key", "key": key, "duration_ms": 200, "reason": reason},
        ensure_ascii=False,
    )
    samples.append(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "<image>Look at the blue player square and the green line. Choose the best next action in JSON.",
                },
                {"role": "assistant", "content": answer_json},
            ],
            "images": [str(img_path)],
        }
    )

(DATA_DIR / "game_action_sft.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")

dataset_info = {
    "game_action_sft": {
        "file_name": "game_action_sft.json",
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
}
(DATA_DIR / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"✅ 成功生成 {len(samples)} 条多模态 ShareGPT 样本 -> {DATA_DIR / 'game_action_sft.json'}")
