from __future__ import annotations

import asyncio
import json
import sys
from openai import AsyncOpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

VLLM_URL = "http://127.0.0.1:28409/v1"
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"


def mcp_tools_to_openai(mcp_tools: list) -> list[dict]:
    """
    TODO（约 7 行）：把 MCP 的 tools_resp.tools 列表翻译成 OpenAI/vLLM 认得的标准 tools 列表：
    """
    res = []
    for t in mcp_tools:
        res.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.inputSchema,
            }
        })
    return res


async def run_agent(user_query: str) -> None:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["/data1/lck/personal/projects/agent-lab/mcp_101/tool_server.py"],
    )
    client = AsyncOpenAI(base_url=VLLM_URL, api_key="EMPTY", timeout=20.0)

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 第 1 拍：自动发现 MCP 工具并翻译给 Qwen
            tools_resp = await session.list_tools()
            openai_tools = mcp_tools_to_openai(tools_resp.tools)

            messages = [{"role": "user", "content": user_query}]
            print(f"[User] {user_query}")

            # 第 2 拍：带 tools 问 Qwen
            resp1 = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=openai_tools,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=256,
            )
            msg1 = resp1.choices[0].message
            messages.append(msg1.model_dump(exclude_none=True))

            # 如果 Qwen 决定调工具，就走第 3、4 拍！
            if msg1.tool_calls:
                for tc in msg1.tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments or "{}")
                    print(f"[Qwen 决定调工具] {fn_name}({fn_args})")

                    # 第 3 拍：交由 MCP Server 真执行！
                    tool_res = await session.call_tool(fn_name, fn_args)
                    tool_text = tool_res.content[0].text
                    print(f"[MCP Server 返回] {tool_text}")

                    # 把工具执行结果按标准 role="tool" 塞回上下文
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_text,
                        }
                    )

                # 第 4 拍：把工具结果交回 Qwen 生成最终回答！
                resp2 = await client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=256,
                )
                print(f"[Qwen 最终回答] {resp2.choices[0].message.content}")
            else:
                print(f"[Qwen 直接回答] {msg1.content}")


if __name__ == "__main__":
    asyncio.run(run_agent("请调用 safe_calc 帮我计算 sqrt(144) + 25 * 3 的结果，并用中文回答我。"))