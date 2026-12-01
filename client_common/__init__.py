"""Shared configuration, MCP runner, and CLI helpers for LLM MCP clients."""

from __future__ import annotations

from client_common.cli import format_exception, run_cli
from client_common.config import (
    DEFAULT_MCP_URL,
    DEFAULT_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    HTTP_TIMEOUT,
    MAX_TURNS,
    ClientConfig,
    ClientConfigError,
    load_repo_env,
    mask_secret,
)
from client_common.mcp_runner import (
    ProviderAdapter,
    ProviderTurnResult,
    ToolCallRequest,
    ToolExecutionResult,
    execute_mcp_tool_call,
    extract_tool_result_text,
    run_mcp_agent_loop,
    run_mcp_demo,
)

__all__ = [
    "ClientConfig",
    "ClientConfigError",
    "DEFAULT_MCP_URL",
    "DEFAULT_PROMPT",
    "DEFAULT_SYSTEM_PROMPT",
    "HTTP_TIMEOUT",
    "MAX_TURNS",
    "ProviderAdapter",
    "ProviderTurnResult",
    "ToolCallRequest",
    "ToolExecutionResult",
    "execute_mcp_tool_call",
    "extract_tool_result_text",
    "format_exception",
    "load_repo_env",
    "mask_secret",
    "run_cli",
    "run_mcp_agent_loop",
    "run_mcp_demo",
]
