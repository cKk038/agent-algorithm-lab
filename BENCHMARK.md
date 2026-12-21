# Benchmark & Experiment Log
| 日期 | 实验项 | 硬件配置 | 关键指标 (TTFT / 吞吐 / 得分) | 显存峰值 | 备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-08 | vLLM 多模态并发压测 (Qwen2.5-VL-3B, BF16, 16 req) | 1×RTX 4090 | c=1: 84.2 tok/s (P50 162.5ms) / c=4: 298.6 tok/s (P50 183.0ms) / c=16: 638.6 tok/s (P50 293.7ms, P95 350.3ms) | ~18 GB (util=0.75) | 16并发总吞吐提升 7.6x |
| 2026-12-11 | PyTorch AMP BF16 + 梯度累积 + DDP (WiderCNN, 4096×128²) | 1×4090 vs 2×4090 (GPU 3,4) | 1 GPU: 6.54s (GBS=128) / 2 GPUs: 4.20s (GBS=256) → 1.56x 加速 | 818.8 MB/card | torchrun NCCL, loss 0.259→0.0027 |
| 2026-12-14 | vLLM 受限解码 50 并发验证 (Qwen2.5-VL-3B, temp=0.7, c=8) | 1×RTX 4090 | 14.65s / JSON语法100%合法 / Pydantic严检 47/50 (94.0%) | ~18 GB | 实测发现 XGrammar 对 float maximum(1.0) 放行了 1.03~1.05，需配合枚举或 clamp 兜底 |

## 2026-12-15 | Decoupled VLMClient (SRP + In-Memory Resize + XGrammar JSON Schema)
- **Model**: `Qwen/Qwen2.5-VL-3B-Instruct` (vLLM local port `28409`)
- **Preprocess**: `1600×1000` raw frame → `PIL.Image.thumbnail((448, 448))` + JPEG Q80
- **Warmup Latency**: `304.1 ms`
- **End-to-End Decision Latency**: `217.5 ms` (`333` prompt tokens + `16` completion tokens, `OK=True`)

## 2026-12-16 | Modular Zero-Shot VLM Agent (4-Game Local Baseline, 0.25 min/game)
- **Model**: `Qwen/Qwen2.5-VL-3B-Instruct` (vLLM local port `28409`, Warmup `270.1 ms` -> 1st-frame `210.0 ms`, **40× faster** than 8.5s cold start)
- **Reliability**: `4/4` games `status=ok`, `121/121 (100.0%)` structured JSON `VLM OK`

| Game | Status | Steps | VLM OK | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `off_line` | `ok` | 38 | `36/36` | `224.4` |
| `blarglike` | `ok` | 27 | `25/25` | `253.9` |
| `asteroid_capitalist` | `ok` | 26 | `24/24` | `341.3` |
| `cavebots` | `ok` | 38 | `36/36` | `254.3` |

## 2026-12-21 | Qwen2.5-VL-3B Multimodal LoRA SFT -> Merge -> vLLM Closed Loop
- **Setup**: Single RTX 4090 (24GB), LLaMA-Factory `0.9.6.dev0`, BF16, `lora_rank=8`, `lora_alpha=16`, `lora_target=all`, `freeze_vision_tower=true`
- **Training**: 120 ShareGPT image-action pairs, 3 epochs (45 steps, effective batch 8), runtime **`85.3s`** (`4.22 samples/s`)
- **Convergence & Size**: Loss **`2.0892 -> 0.0159`**, LoRA adapter only **`58 MB`** (<1% of 7.1 GB merged model)
- **Unconstrained vLLM Eval (No `response_format`)**: **`3 / 3 (100%)`** native valid JSON & exact spatial action match on unseen coordinates
