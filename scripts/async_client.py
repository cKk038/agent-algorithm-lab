import asyncio
import base64
import io
import math
import time
from dataclasses import dataclass
from openai import AsyncOpenAI
from PIL import Image, ImageDraw


# 1. 用 @dataclass 定义一个“结构体”，用来装单次请求的返回统计结果
@dataclass
class RequestResult:
    ok: bool                     # 请求是否成功
    latency_s: float             # 单次请求耗时（秒）
    completion_tokens: int = 0   # 模型输出的 token 数（默认 0）
    error: str = ""              # 失败时的报错信息（默认空字符串）


def make_test_image_b64() -> str:
    """在内存中画一张 512x512 测试图，转成 base64 字符串给 VLM。"""
    img = Image.new("RGB", (512, 512), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((80, 80, 240, 240), fill=(220, 40, 40))       # 左上红圆
    draw.rectangle((280, 260, 440, 420), fill=(40, 90, 220))   # 右下蓝方

    buf = io.BytesIO()                 # 在内存里开辟一个虚拟文件缓冲区
    img.save(buf, format="PNG")        # 把图片以 PNG 格式写入内存
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def calc_percentile(sorted_values: list[float], p: float) -> float:
    """计算已升序排好序的列表的第 p 分位数（如 p=50 为中位数 P50，p=95 为 P95）。"""
    if not sorted_values:
        return 0.0
    # 例如 16 个数求 P95：ceil(16 * 0.95) - 1 = 16 - 1 = 15（即第 16 个、最慢的那个数）
    idx = math.ceil(len(sorted_values) * p / 100.0) - 1
    idx = min(len(sorted_values) - 1, max(0, idx))  # 防止下标越界
    return sorted_values[idx]


# 2. async def 表示这是一个异步协程函数
async def send_one_request(
    client: AsyncOpenAI,
    model: str,
    b64_img: str,
    sem: asyncio.Semaphore,
    timeout_s: float = 30.0,
) -> RequestResult:
    """发送 1 条异步多模态请求，带并发限流、超时熔断与异常捕获。"""
    # async with sem 相当于“领一张通行证”，超过并发上限的协程会在此排队等待
    async with sem:
        t0 = time.perf_counter()
        try:
            # 组装异步请求协程，但还没真正等待返回
            coro = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                            },
                            {
                                "type": "text",
                                "text": "用一句话描述图片中的图形和颜色。",
                            },
                        ],
                    }
                ],
                max_tokens=128,
                temperature=0.0,
            )
            # await 挂起当前协程等待 vLLM 返回；若超过 timeout_s 秒自动抛出 TimeoutError
            resp = await asyncio.wait_for(coro, timeout=timeout_s)
            latency = time.perf_counter() - t0
            tokens = resp.usage.completion_tokens if resp.usage else 0
            return RequestResult(ok=True, latency_s=latency, completion_tokens=tokens)

        except asyncio.TimeoutError:
            latency = time.perf_counter() - t0
            return RequestResult(ok=False, latency_s=latency, error=f"Timeout > {timeout_s}s")

        except Exception as e:
            # 兜住其他任意异常（如连接断开），防止单个失败把整个 16 并发压测炸掉
            latency = time.perf_counter() - t0
            return RequestResult(ok=False, latency_s=latency, error=f"{type(e).__name__}: {e}")


async def run_benchmark(
    base_url: str,
    model: str,
    total_requests: int = 16,
    concurrency: int = 16,
) -> None:
    """先做 1 次预热，再并发发射 total_requests 条请求并统计延迟与吞吐。"""
    b64_img = make_test_image_b64()
    sem = asyncio.Semaphore(concurrency)

    # async with 管理客户端连接池，代码块结束自动安全关闭底层网络套接字
    async with AsyncOpenAI(base_url=base_url, api_key="EMPTY") as client:
        # Step 1: Warmup 预热（不计入正式统计，规避冷启动 18 秒偏差）
        print("[1/2] 正在执行 Warmup 预热请求...")
        warmup = await send_one_request(client, model, b64_img, sem)
        print(f"      Warmup 完成 | ok={warmup.ok} | 耗时={warmup.latency_s * 1000:.1f} ms")
        if not warmup.ok:
            print(f"      Warmup 失败，请检查 vLLM 服务是否已启动：{warmup.error}")
            return

        # Step 2: 正式并发压测
        print(f"[2/2] 正在发起 {total_requests} 条请求（最大并发={concurrency}）...")
        wall_t0 = time.perf_counter()

        # 列表推导式：一口气创建 16 个待执行的协程任务对象
        tasks = [
            send_one_request(client, model, b64_img, sem)
            for _ in range(total_requests)
        ]
        # *tasks 把列表拆成 16 个独立参数传给 gather，同时并发执行并等全部返回
        results: list[RequestResult] = await asyncio.gather(*tasks)

        wall_time = time.perf_counter() - wall_t0

    # Step 3: 汇总统计指标
    ok_results = [r for r in results if r.ok]
    fail_results = [r for r in results if not r.ok]

    latencies = sorted(r.latency_s for r in ok_results)
    total_tokens = sum(r.completion_tokens for r in ok_results)
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p50_lat = calc_percentile(latencies, 50)
    p95_lat = calc_percentile(latencies, 95)

    print("\n================ 并发压测报告 ================")
    print(f"模型名称:     {model}")
    print(f"成功率:       {len(ok_results)} / {total_requests} ({len(ok_results)/total_requests*100:.1f}%)")
    print(f"总挂钟耗时:   {wall_time:.2f} s")
    print(f"平均延迟:     {avg_lat * 1000:.1f} ms")
    print(f"P50 延迟:     {p50_lat * 1000:.1f} ms")
    print(f"P95 延迟:     {p95_lat * 1000:.1f} ms")
    print(f"请求吞吐:     {len(ok_results) / wall_time:.2f} req/s")
    print(f"总 Token 吞吐: {total_tokens / wall_time:.1f} tokens/s")
    min_lat = latencies[0] if latencies else 0.0
    max_lat = latencies[-1] if latencies else 0.0
    print(f"最快请求耗时：   {min_lat * 1000:.1f}ms")
    print(f"最慢请求耗时：   {max_lat * 1000:.1f}ms")

    if fail_results:
        print("\n前 3 条失败原因:")
        for i, r in enumerate(fail_results[:3], start=1):
            print(f"  {i}. {r.error}")

async def main() -> None:
    for conc in [1, 4, 16]:
        print(f"concurrency={conc}")
        asyncio.run(
            run_benchmark(
                base_url="http://127.0.0.1:28409/v1",
                model="Qwen/Qwen2.5-VL-3B-Instruct",
                total_requests=16,
                concurrency=conc,
            )


# 只有直接运行 `python scripts/async_client.py` 时才执行；被别的文件 import 时不会自动跑
if __name__ == "__main__":
    # asyncio.run() 是启动异步世界（Event Loop）的唯一总入口
    asyncio.run(main())