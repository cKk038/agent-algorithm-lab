from __future__ import annotations

import json
import math
from pathlib import Path
from PIL import Image
from mcp.server.mcpserver import MCPServer

# 创建一个名为 "agent-tools" 的 MCP Server 实例
mcp = MCPServer("agent-tools")
LOG_FILE = Path("/data1/lck/personal/projects/agent-lab/mcp_101/agent_events.jsonl")


# 【示范工具 1】屏幕截图读取：注意参数类型标注和 docstring 会自动变成给大模型看的工具说明书！
@mcp.tool()
def inspect_image_meta(image_path: str) -> str:
    """Inspect a local screenshot image and return its width, height, and file size in KB."""
    p = Path(image_path)
    if not p.exists():
        return f"Error: file not found: {image_path}"
    with Image.open(p) as img:
        w, h = img.size
    size_kb = p.stat().st_size / 1024.0
    return json.dumps({"width": w, "height": h, "size_kb": round(size_kb, 1)})


# 【TODO 1｜工具 2】结构化日志记录（约 6 行）：
@mcp.tool()
def log_agent_event(turn: int, action: str, note: str = "") -> str:
    """Append one structured JSONL event record for an agent step."""
    # 你的代码写在这里
    record = {"turn": turn, "action": action, "note": note}
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return f"Logged turn {turn}: {action}"


# 【TODO 2｜工具 3】本地安全数学计算沙盒（约 6 行）：
@mcp.tool()
def safe_calc(expression: str) -> str:
    """Safely evaluate a basic math expression (e.g. 'sqrt(16) + 3 * 5') and return the result."""
    # 你的代码写在这里
    allowed = {"__builtins__": {}, "abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}
    try:
        result = eval(expression, allowed, {})
        return f"Result: {result}"
    except Exception as e:
        return f"CalcError: {type(e).__name__}: {e}"


if __name__ == "__main__":
    # 默认以 stdio（标准输入输出管道）方式启动 MCP Server，零端口冲突！
    mcp.run()