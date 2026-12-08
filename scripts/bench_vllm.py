import base64
import io
import time
from openai import OpenAI
from PIL import Image, ImageDraw
# 1. 在内存中生成一张 512x512 测试图片（红圆 + 蓝框），不依赖外部图片文件
img = Image.new("RGB", (512, 512), color=(240, 240, 240))
draw = ImageDraw.Draw(img)
draw.ellipse((80, 80, 240, 240), fill=(220, 40, 40))
draw.rectangle((280, 260, 440, 420), fill=(40, 90, 220))
buf = io.BytesIO()
img.save(buf, format="PNG")
b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")
# 2. 连接本地 vLLM OpenAI 兼容接口（专属端口 28409）
client = OpenAI(base_url="http://127.0.0.1:28409/v1", api_key="EMPTY")
t0 = time.perf_counter()
ttft = None
chunks = []
stream = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                {"type": "text", "text": "描述这张图片里有哪些颜色和形状，以及它们的相对位置。"},
            ],
        }
    ],
    max_tokens=256,
    temperature=0.0,
    stream=True,
    stream_options={"include_usage": True},
)
usage = None
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        if ttft is None:
            ttft = time.perf_counter() - t0
        chunks.append(chunk.choices[0].delta.content)
    if chunk.usage is not None:
        usage = chunk.usage
total_time = time.perf_counter() - t0
reply = "".join(chunks)
comp_tokens = usage.completion_tokens if usage else len(chunks)
decode_time = max(total_time - (ttft or 0.0), 1e-6)
print("=== 模型回复 ===")
print(reply)
print("\n=== 性能指标 ===")
print(f"TTFT (首字延迟): {ttft * 1000:.1f} ms")
print(f"总耗时:          {total_time:.2f} s")
print(f"输出 Token 数:   {comp_tokens}")
print(f"Decode 吞吐:     {comp_tokens / decode_time:.1f} tokens/s")
