from __future__ import annotations

import asyncio
import json
import sys
from openai import AsyncOpenAI
from pydantic import BaseModel
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

VLLM_URL = "http://127.0.0.1:28409/v1"
MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"


class ToolCallDecision(BaseModel):
    """用受限解码统一兼容不支持原生 chat_template tools 的开源 VLM"""
    use_tool: bool
    tool_name: str = ""
    arguments_json: str = "{}"


def mcp_tools_to_openai(mcp_tools: list) -> list[dict]:
    """
    把 MCP 的 tools_resp.tools 列表翻译成 OpenAI/vLLM 认得的标准 tools 列表：
    """
    res = []
    for t in mcp_tools:
        res.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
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

            # 第 1 拍：从 MCP Server 自动发现工具
            tools_resp = await session.list_tools()
            openai_tools = mcp_tools_to_openai(tools_resp.tools)
            tools_str = json.dumps(openai_tools, ensure_ascii=False, indent=2)

            system_prompt = (
                "You are an AI agent with access to external MCP tools.\n"
                f"Available tools:\n{tools_str}\n\n"
                "If a tool is needed, set use_tool=true, tool_name to the exact tool name, "
                "and arguments_json to a valid JSON string matching the tool parameters."
            )
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "tool_call_decision",
                    "schema": ToolCallDecision.model_json_schema(),
                    "strict": True,
                },
            }

            print(f"[User] {user_query}")

            # 第 2 拍：用受限解码让 Qwen 决定是否调用 MCP 工具
            resp1 = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query},
                ],
                response_format=response_format,
                temperature=0.0,
                max_tokens=256,
            )
            msg1 = resp1.choices[0].message
            decision = ToolCallDecision.model_validate_json(msg1.content or "{}")
            print(f"[Qwen 决策] {decision}")

            #messages.append(msg1.model_dump(exclude_none=True))

            # 如果 Qwen 决定调工具，就走第 3、4 拍！
            if decision.use_tool:
                # 第 3 拍：调用 MCP Server
                fn_args = json.loads(decision.arguments_json or "{}")
                tool_res = await session.call_tool(decision.tool_name, fn_args)
                tool_text = tool_res.content[0].text
                print(f"[MCP Server 返回] {tool_text}")

                # 第 4 拍：把工具真实结果喂回 Qwen 生成最终人话回答
                resp2 = await client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "user", "content": user_query},
                        {"role": "assistant", "content": f"I called `{decision.tool_name}` with {fn_args}."},
                        {"role": "user", "content": f"Tool observation: {tool_text}\nPlease answer the user concisely in Chinese."},
                    ],
                    temperature = 0.0,
                    max_tokens = 256,
                )
                print(f"[Qwen 最终回答] {resp2.choices[0].message.content}")


if __name__ == "__main__":
    asyncio.run(run_agent("请调用 inspect_image_meta 检查 /data1/lck/personal/projects/sft-lab/data/images/sample_000.jpg 的宽高和文件大小，并用中文告诉我。"))