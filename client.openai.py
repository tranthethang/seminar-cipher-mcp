"""Step-by-step demo: OpenAI-compatible LLM calling the remote Cipher MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx2
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

DEFAULT_MCP_URL = "https://cipher-mcp.onrender.com/mcp"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_PROMPT = (
    "Hãy mã hóa chuỗi 'Hello MCP Seminar 2026!' với passphrase 'my-secret-pass', "
    "sau đó giải mã lại token vừa nhận được bằng cùng passphrase để kiểm chứng."
)
MAX_TURNS = 8
HTTP_TIMEOUT = httpx2.Timeout(60.0, connect=15.0)


def resolve_chat_completions_url(raw_url: str) -> str:
    """Normalize OPENAI_API_URL to a /chat/completions endpoint, preserving query params."""
    parts = urlsplit(raw_url.strip())
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def mask_secret(value: str) -> str:
    if not value:
        return "(not set)"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


def mcp_tools_to_openai(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convert MCP Tool definitions into OpenAI function-calling tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            },
        }
        for tool in mcp_tools
    ]


def extract_tool_result_text(result: Any) -> str:
    """Extract readable text from an MCP CallToolResult."""
    parts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))
    if parts:
        return "\n".join(parts)
    if getattr(result, "structured_content", None) is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    return ""


async def call_openai_chat(
    http: httpx2.AsyncClient,
    endpoint: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    reasoning_effort: str = "",
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {"model": model, "messages": messages}
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    response = await http.post(endpoint, headers=headers, json=payload)
    if response.status_code >= 400:
        raise RuntimeError(f"OpenAI API error {response.status_code}: {response.text}")

    data = response.json()
    if not isinstance(data, dict) or not data.get("choices"):
        raise RuntimeError(f"Unexpected OpenAI API response: {response.text}")
    return data


async def execute_mcp_tool_call(
    session: ClientSession,
    tool_call: dict[str, Any],
    turn: int,
    idx: int,
) -> dict[str, Any]:
    """Execute one LLM tool_call against the MCP session and return a tool message."""
    tool_call_id = tool_call.get("id", f"call_{turn}_{idx}")
    fn = tool_call.get("function") or {}
    tool_name = fn.get("name", "")
    raw_args = fn.get("arguments")

    print(f"\n  [MCP Call {turn}.{idx}] -> {tool_name}")
    try:
        if isinstance(raw_args, dict):
            tool_args = raw_args
        else:
            tool_args = json.loads((raw_args or "").strip() or "{}")
        if not isinstance(tool_args, dict):
            raise ValueError("Tool arguments must be a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        err_msg = f"ERROR: Invalid arguments for {tool_name}: {exc}"
        print(f"  [MCP Result {turn}.{idx}] <- {err_msg}")
        return {"role": "tool", "tool_call_id": tool_call_id, "content": err_msg}

    print(f"    args  : {json.dumps(tool_args, ensure_ascii=False)}")
    mcp_res = await session.call_tool(tool_name, tool_args)
    res_text = extract_tool_result_text(mcp_res)
    if getattr(mcp_res, "is_error", False):
        res_text = f"ERROR: {res_text}"

    print(f"  [MCP Result {turn}.{idx}] <- {res_text}")
    return {"role": "tool", "tool_call_id": tool_call_id, "content": res_text}


async def run_agent_loop(
    session: ClientSession,
    http: httpx2.AsyncClient,
    endpoint: str,
    api_key: str,
    model: str,
    openai_tools: list[dict[str, Any]],
    prompt: str,
    reasoning_effort: str = "",
) -> None:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to Cipher MCP tools. "
                "Use the provided tools when asked to encrypt or decrypt text, "
                "and explain the steps clearly."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    for turn in range(1, MAX_TURNS + 1):
        print(f"\n--- [Turn {turn}] Calling LLM ({model}) ---")
        data = await call_openai_chat(
            http=http,
            endpoint=endpoint,
            api_key=api_key,
            model=model,
            messages=messages,
            tools=openai_tools,
            reasoning_effort=reasoning_effort,
        )

        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        assistant_msg = choice.get("message") or {}
        tool_calls = assistant_msg.get("tool_calls") or []

        print(f"  finish_reason : {finish_reason}")
        if assistant_msg.get("content"):
            print(f"  assistant text: {assistant_msg['content']}")
        print(f"  tool_calls    : {len(tool_calls)}")

        # Keep only standard OpenAI assistant fields to avoid proxy 400s on extra keys.
        clean_assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_msg.get("content"),
        }
        if tool_calls:
            clean_assistant_msg["tool_calls"] = tool_calls
        messages.append(clean_assistant_msg)

        if not tool_calls:
            print("\n" + "=" * 72)
            print("[STEP 5] Final LLM Response:")
            print(assistant_msg.get("content") or "")
            print("=" * 72)
            return

        for idx, tc in enumerate(tool_calls, start=1):
            tool_msg = await execute_mcp_tool_call(session, tc, turn, idx)
            messages.append(tool_msg)

    print(f"\nReached MAX_TURNS ({MAX_TURNS}) without a final non-tool response.")


async def run_demo(prompt: str) -> None:
    env_path = Path(__file__).with_name(".env")
    load_dotenv(env_path if env_path.exists() else None)

    raw_openai_url = os.getenv("OPENAI_API_URL") or DEFAULT_OPENAI_URL
    openai_endpoint = resolve_chat_completions_url(raw_openai_url)
    openai_model = os.getenv("OPENAI_API_MODEL") or DEFAULT_OPENAI_MODEL
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    reasoning_effort = os.getenv("OPENAI_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip()
    mcp_url = os.getenv("MCP_URL") or DEFAULT_MCP_URL

    print("=" * 72)
    print("[STEP 1] Configuration (.env)")
    print(f"  OPENAI_API_URL   : {openai_endpoint}")
    print(f"  OPENAI_API_MODEL : {openai_model}")
    print(f"  OPENAI_API_KEY   : {mask_secret(openai_api_key)}")
    print(f"  MCP_URL          : {mcp_url}")

    print("\n" + "=" * 72)
    print("[STEP 2] Connecting to MCP server & initializing session...")
    async with (
        httpx2.AsyncClient(timeout=HTTP_TIMEOUT) as mcp_http,
        httpx2.AsyncClient(timeout=HTTP_TIMEOUT) as llm_http,
    ):
        async with streamable_http_client(mcp_url, http_client=mcp_http) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await session.initialize()
                print(f"  Connected! Server info: {init_result.server_info}")

                print("\n" + "=" * 72)
                print("[STEP 3] Discovering MCP tools (tools/list)...")
                tools_result = await session.list_tools()
                for t in tools_result.tools:
                    lines = (t.description or "").strip().splitlines()
                    first_line = lines[0] if lines else "(no description)"
                    print(f"  - {t.name}: {first_line}")

                openai_tools = mcp_tools_to_openai(tools_result.tools)
                print(
                    f"  Converted {len(openai_tools)} MCP tool(s) to OpenAI tool schema."
                )

                print("\n" + "=" * 72)
                print("[STEP 4] Starting LLM <-> MCP tool-calling loop")
                print(f"  User prompt: {prompt}")

                await run_agent_loop(
                    session=session,
                    http=llm_http,
                    endpoint=openai_endpoint,
                    api_key=openai_api_key,
                    model=openai_model,
                    openai_tools=openai_tools,
                    prompt=prompt,
                    reasoning_effort=reasoning_effort,
                )


def format_exception(exc: BaseException) -> list[str]:
    """Flatten ExceptionGroup / BaseExceptionGroup into readable leaf error messages."""
    if isinstance(exc, BaseExceptionGroup):
        lines: list[str] = []
        for sub in exc.exceptions:
            lines.extend(format_exception(sub))
        return lines
    return [f"{type(exc).__name__}: {exc}"]


def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip() or DEFAULT_PROMPT
    try:
        asyncio.run(run_demo(prompt))
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except BaseException as exc:
        for msg in format_exception(exc):
            print(f"\n[ERROR] {msg}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
