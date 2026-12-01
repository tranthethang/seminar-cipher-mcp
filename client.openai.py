"""Step-by-step demo: OpenAI-compatible LLM calling the remote Cipher MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlsplit, urlunsplit

import httpx2

from client_common import (
    ClientConfig,
    ProviderTurnResult,
    ToolCallRequest,
    ToolExecutionResult,
    load_repo_env,
    mask_secret,
    run_cli,
    run_mcp_demo,
)

DEFAULT_OPENAI_URL: Final[str] = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL: Final[str] = "gpt-6-luna"
DEFAULT_REASONING_EFFORT: Final[str] = "none"


class OpenAIConfigError(ValueError):
    """Raised when OpenAI client configuration is invalid."""


class OpenAIAPIError(RuntimeError):
    """Raised when the OpenAI-compatible API returns an error or unexpected payload."""


def resolve_chat_completions_url(raw_url: str) -> str:
    """Normalize OPENAI_API_URL to a /chat/completions endpoint, preserving query params."""
    parts = urlsplit(raw_url.strip())
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


@dataclass(frozen=True)
class OpenAIConfig:
    """Immutable OpenAI-compatible provider configuration."""

    endpoint: str
    model: str
    api_key: str
    reasoning_effort: str = DEFAULT_REASONING_EFFORT

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise OpenAIConfigError("OPENAI_API_URL must not be empty.")
        if not self.model.strip():
            raise OpenAIConfigError("OPENAI_API_MODEL must not be empty.")

    @classmethod
    def from_env(cls) -> OpenAIConfig:
        """Load OpenAI provider configuration from environment variables."""
        raw_url = os.getenv("OPENAI_API_URL") or DEFAULT_OPENAI_URL
        endpoint = resolve_chat_completions_url(raw_url)
        model = (os.getenv("OPENAI_API_MODEL") or DEFAULT_OPENAI_MODEL).strip()
        api_key = os.getenv("OPENAI_API_KEY", "")
        reasoning_effort = os.getenv(
            "OPENAI_REASONING_EFFORT", DEFAULT_REASONING_EFFORT
        ).strip()
        return cls(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
        )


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


class OpenAIAdapter:
    """ProviderAdapter implementation for OpenAI-compatible Chat Completions APIs."""

    def __init__(self, config: OpenAIConfig) -> None:
        self._config = config

    @property
    def model(self) -> str:
        """Return the configured OpenAI model name."""
        return self._config.model

    def convert_tools(self, mcp_tools: list[Any]) -> list[dict[str, Any]]:
        """Convert MCP tools into OpenAI function-calling schemas."""
        return mcp_tools_to_openai(mcp_tools)

    def init_messages(self, prompt: str, system_prompt: str) -> list[dict[str, Any]]:
        """Build initial OpenAI system and user messages."""
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

    async def call_llm(
        self,
        http: httpx2.AsyncClient,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderTurnResult:
        """Call the OpenAI Chat Completions endpoint and normalize the turn result."""
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["Authorization"] = f"Bearer {self._config.api_key}"

        payload: dict[str, Any] = {"model": self._config.model, "messages": messages}
        if self._config.reasoning_effort:
            payload["reasoning_effort"] = self._config.reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = await http.post(self._config.endpoint, headers=headers, json=payload)
        if response.status_code >= 400:
            raise OpenAIAPIError(
                f"OpenAI API error {response.status_code}: {response.text}"
            )

        data = response.json()
        if not isinstance(data, dict) or not data.get("choices"):
            raise OpenAIAPIError(f"Unexpected OpenAI API response: {response.text}")

        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        assistant_msg = choice.get("message") or {}
        raw_tool_calls = assistant_msg.get("tool_calls") or []

        # Keep only standard OpenAI assistant fields to avoid proxy 400s on extra keys.
        clean_assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_msg.get("content"),
        }
        if raw_tool_calls:
            clean_assistant_msg["tool_calls"] = raw_tool_calls

        requests: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw_tool_calls, start=1):
            fn = tc.get("function") or {}
            requests.append(
                ToolCallRequest(
                    call_id=tc.get("id") or f"call_{idx}",
                    name=fn.get("name", ""),
                    arguments=fn.get("arguments"),
                )
            )

        return ProviderTurnResult(
            finish_reason=finish_reason,
            assistant_text=assistant_msg.get("content"),
            tool_calls=tuple(requests),
            raw_message=clean_assistant_msg,
        )

    def append_tool_results(
        self,
        messages: list[dict[str, Any]],
        turn_result: ProviderTurnResult,
        tool_results: list[ToolExecutionResult],
    ) -> None:
        """Append the assistant message and tool-result messages to conversation history."""
        if turn_result.raw_message is not None:
            messages.append(turn_result.raw_message)
        for result in tool_results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call_id,
                    "content": result.output,
                }
            )


async def run_demo(prompt: str) -> None:
    """Load configuration and execute the OpenAI <-> Cipher MCP demo."""
    load_repo_env()
    client_config = ClientConfig.from_env(prompt=prompt)
    openai_config = OpenAIConfig.from_env()
    adapter = OpenAIAdapter(openai_config)

    await run_mcp_demo(
        config=client_config,
        adapter=adapter,
        provider_label="OpenAI",
        config_lines=[
            ("OPENAI_API_URL", openai_config.endpoint),
            ("OPENAI_API_MODEL", openai_config.model),
            ("OPENAI_API_KEY", mask_secret(openai_config.api_key)),
        ],
    )


def main() -> None:
    """CLI entrypoint for the OpenAI MCP client."""
    run_cli(run_demo)


if __name__ == "__main__":
    main()
