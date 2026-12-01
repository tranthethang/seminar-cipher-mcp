"""Shared MCP session lifecycle and multi-turn LLM tool-calling runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from client_common.config import (
    DEFAULT_SYSTEM_PROMPT,
    HTTP_TIMEOUT,
    MAX_TURNS,
    ClientConfig,
)


@dataclass(frozen=True)
class ToolCallRequest:
    """Provider-agnostic representation of a single LLM tool call."""

    call_id: str
    name: str
    arguments: dict[str, Any] | str | None


@dataclass(frozen=True)
class ToolExecutionResult:
    """Outcome of executing a single MCP tool call."""

    call_id: str
    name: str
    output: str
    is_error: bool = False


@dataclass(frozen=True)
class ProviderTurnResult:
    """Normalized response from one LLM provider turn."""

    finish_reason: str | None
    assistant_text: str | None
    tool_calls: tuple[ToolCallRequest, ...]
    raw_message: Any = None


class ProviderAdapter(Protocol):
    """Protocol implemented by each LLM provider adapter."""

    @property
    def model(self) -> str:
        """Return the active model identifier for logging."""
        ...

    def convert_tools(self, mcp_tools: list[Any]) -> Any:
        """Convert MCP Tool definitions into the provider's tool schema."""
        ...

    def init_messages(self, prompt: str, system_prompt: str) -> Any:
        """Initialize provider-specific conversation state."""
        ...

    async def call_llm(
        self,
        http: httpx2.AsyncClient,
        messages: Any,
        tools: Any,
    ) -> ProviderTurnResult:
        """Invoke the LLM provider for one turn and normalize its response."""
        ...

    def append_tool_results(
        self,
        messages: Any,
        turn_result: ProviderTurnResult,
        tool_results: list[ToolExecutionResult],
    ) -> None:
        """Append the assistant turn and MCP tool results to conversation state."""
        ...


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


async def execute_mcp_tool_call(
    session: ClientSession,
    tool_call: ToolCallRequest,
    turn: int,
    idx: int,
) -> ToolExecutionResult:
    """Execute one LLM tool call against the MCP session and return its result."""
    print(f"\n  [MCP Call {turn}.{idx}] -> {tool_call.name}")
    try:
        if isinstance(tool_call.arguments, dict):
            tool_args = tool_call.arguments
        else:
            raw_text = (tool_call.arguments or "").strip() or "{}"
            tool_args = json.loads(raw_text)
        if not isinstance(tool_args, dict):
            raise ValueError("Tool arguments must be a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        err_msg = f"ERROR: Invalid arguments for {tool_call.name}: {exc}"
        print(f"  [MCP Result {turn}.{idx}] <- {err_msg}")
        return ToolExecutionResult(
            call_id=tool_call.call_id,
            name=tool_call.name,
            output=err_msg,
            is_error=True,
        )

    print(f"    args  : {json.dumps(tool_args, ensure_ascii=False)}")
    mcp_res = await session.call_tool(tool_call.name, tool_args)
    res_text = extract_tool_result_text(mcp_res)
    is_error = bool(getattr(mcp_res, "is_error", False))
    if is_error:
        res_text = f"ERROR: {res_text}"

    print(f"  [MCP Result {turn}.{idx}] <- {res_text}")
    return ToolExecutionResult(
        call_id=tool_call.call_id,
        name=tool_call.name,
        output=res_text,
        is_error=is_error,
    )


async def run_mcp_agent_loop(
    session: ClientSession,
    http: httpx2.AsyncClient,
    adapter: ProviderAdapter,
    provider_tools: Any,
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_turns: int = MAX_TURNS,
) -> str | None:
    """Run the multi-turn LLM <-> MCP tool-calling loop until a final response or limit."""
    messages = adapter.init_messages(prompt, system_prompt)

    for turn in range(1, max_turns + 1):
        print(f"\n--- [Turn {turn}] Calling LLM ({adapter.model}) ---")
        turn_result = await adapter.call_llm(
            http=http,
            messages=messages,
            tools=provider_tools,
        )

        print(f"  finish_reason : {turn_result.finish_reason}")
        if turn_result.assistant_text:
            print(f"  assistant text: {turn_result.assistant_text}")
        print(f"  tool_calls    : {len(turn_result.tool_calls)}")

        if not turn_result.tool_calls:
            final_text = turn_result.assistant_text or ""
            print("\n" + "=" * 72)
            print("[STEP 5] Final LLM Response:")
            print(final_text)
            print("=" * 72)
            return final_text

        tool_results: list[ToolExecutionResult] = []
        for idx, tc in enumerate(turn_result.tool_calls, start=1):
            result = await execute_mcp_tool_call(session, tc, turn, idx)
            tool_results.append(result)

        adapter.append_tool_results(messages, turn_result, tool_results)

    print(f"\nReached MAX_TURNS ({max_turns}) without a final non-tool response.")
    return None


async def run_mcp_demo(
    config: ClientConfig,
    adapter: ProviderAdapter,
    provider_label: str,
    config_lines: list[tuple[str, str]] | None = None,
) -> str | None:
    """Connect to the MCP server, discover tools, and run the provider agent loop."""
    print("=" * 72)
    print("[STEP 1] Configuration (.env)")
    for key, value in config_lines or []:
        print(f"  {key:<17}: {value}")
    print(f"  {'MCP_URL':<17}: {config.mcp_url}")

    print("\n" + "=" * 72)
    print("[STEP 2] Connecting to MCP server & initializing session...")
    async with (
        httpx2.AsyncClient(timeout=HTTP_TIMEOUT) as mcp_http,
        httpx2.AsyncClient(timeout=HTTP_TIMEOUT) as llm_http,
    ):
        async with streamable_http_client(config.mcp_url, http_client=mcp_http) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                init_result = await session.initialize()
                print(f"  Connected! Server info: {init_result.server_info}")

                print("\n" + "=" * 72)
                print("[STEP 3] Discovering MCP tools (tools/list)...")
                tools_result = await session.list_tools()
                for tool in tools_result.tools:
                    lines = (tool.description or "").strip().splitlines()
                    first_line = lines[0] if lines else "(no description)"
                    print(f"  - {tool.name}: {first_line}")

                provider_tools = adapter.convert_tools(tools_result.tools)
                print(
                    f"  Converted {len(tools_result.tools)} MCP tool(s) to "
                    f"{provider_label} tool schema."
                )

                print("\n" + "=" * 72)
                print("[STEP 4] Starting LLM <-> MCP tool-calling loop")
                print(f"  User prompt: {config.prompt}")

                return await run_mcp_agent_loop(
                    session=session,
                    http=llm_http,
                    adapter=adapter,
                    provider_tools=provider_tools,
                    prompt=config.prompt,
                    system_prompt=config.system_prompt,
                    max_turns=config.max_turns,
                )
