from __future__ import annotations

import asyncio
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    # 1. 告诉 MCP Client：用当前 Python 启动我们的 tool_server.py 子进程（stdio 管道通信）
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["/data1/lck/personal/projects/agent-lab/mcp_101/tool_server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 2. MCP 握手初始化
            await session.initialize()

            # 3. 自动发现 Server 暴露的全部工具（验证“USB-C 即插即用”！）
            tools_resp = await session.list_tools()
            print(f"=== 自动发现 {len(tools_resp.tools)} 个 MCP 工具 ===")
            for t in tools_resp.tools:
                print(f"  - {t.name}: {t.description}")

            # 4. 依次真刀真枪调用 3 个工具！
            print("\n=== 依次调用 MCP 工具 ===")
            r1 = await session.call_tool("log_agent_event", {"turn": 1, "action": "ArrowLeft", "note": "躲避橙色方块"})
            print("1) log_agent_event ->", r1.content[0].text)

            r2 = await session.call_tool("safe_calc", {"expression": "sqrt(16) + 3 * 5"})
            print("2) safe_calc (正常) ->", r2.content[0].text)

            r3 = await session.call_tool("safe_calc", {"expression": "__import__('os').system('echo hacked')"})
            print("3) safe_calc (恶意拦截) ->", r3.content[0].text)

            r4 = await session.call_tool("inspect_image_meta", {"image_path": "/data1/lck/personal/projects/sft-lab/data/images/sample_000.jpg"})
            print("4) inspect_image_meta ->", r4.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
