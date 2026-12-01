"""Step-by-step demo: Google Gemini v1beta LLM calling the remote Cipher MCP server."""

from __future__ import annotations

import json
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

DEFAULT_GEMINI_URL: Final[str] = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL: Final[str] = "gemini-3.5-flash-lite"


class GeminiConfigError(ValueError):
    """Raised when Gemini client configuration is invalid."""


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini API returns an error or unexpected payload."""


def resolve_generate_content_url(raw_url: str, model: str) -> str:
    """Normalize GEMINI_API_URL to a /models/{model}:generateContent endpoint."""
    parts = urlsplit(raw_url.strip())
    path = parts.path.rstrip("/")
    if not path.endswith(":generateContent"):
        if path.endswith(f"/models/{model}"):
            path = f"{path}:generateContent"
        elif path.endswith("/models"):
            path = f"{path}/{model}:generateContent"
        else:
            path = f"{path}/models/{model}:generateContent"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


@dataclass(frozen=True)
class GeminiConfig:
    """Immutable Google Gemini v1beta provider configuration."""

    endpoint: str
    model: str
    api_key: str

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise GeminiConfigError("GEMINI_API_URL must not be empty.")
        if not self.model.strip():
            raise GeminiConfigError("GEMINI_API_MODEL must not be empty.")

    @classmethod
    def from_env(cls) -> GeminiConfig:
        """Load Gemini provider configuration from environment variables."""
        raw_url = os.getenv("GEMINI_API_URL") or DEFAULT_GEMINI_URL
        model = (os.getenv("GEMINI_API_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        api_key = os.getenv("GEMINI_API_KEY", "")
        endpoint = resolve_generate_content_url(raw_url, model)
        return cls(endpoint=endpoint, model=model, api_key=api_key)


def mcp_tools_to_gemini(mcp_tools: list[Any]) -> list[dict[str, Any]]:
    """Convert MCP Tool definitions into Gemini v1beta functionDeclarations."""
    if not mcp_tools:
        return []
    declarations = [
        {
            "name": tool.name,
            "description": tool.description or "",
            "parametersJsonSchema": tool.input_schema or {"type": "object", "properties": {}},
        }
        for tool in mcp_tools
    ]
    return [{"functionDeclarations": declarations}]


class GeminiAdapter:
    """ProviderAdapter implementation for Google Gemini v1beta generateContent."""

    def __init__(self, config: GeminiConfig) -> None:
        self._config = config

    @property
    def model(self) -> str:
        """Return the configured Gemini model name."""
        return self._config.model

    def convert_tools(self, mcp_tools: list[Any]) -> list[dict[str, Any]]:
        """Convert MCP tools into Gemini functionDeclarations."""
        return mcp_tools_to_gemini(mcp_tools)

    def init_messages(self, prompt: str, system_prompt: str) -> dict[str, Any]:
        """Build initial Gemini systemInstruction and contents state."""
        state: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        }
        if system_prompt:
            state["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        return state

    async def call_llm(
        self,
        http: httpx2.AsyncClient,
        messages: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> ProviderTurnResult:
        """Call the Gemini generateContent endpoint and normalize the turn result."""
        headers = {"Content-Type": "application/json"}
        if self._config.api_key:
            headers["x-goog-api-key"] = self._config.api_key

        payload: dict[str, Any] = {"contents": messages["contents"]}
        if messages.get("systemInstruction"):
            payload["systemInstruction"] = messages["systemInstruction"]
        if tools:
            payload["tools"] = tools

        logged_headers = {
            k: (mask_secret(v) if k.lower() == "x-goog-api-key" else v)
            for k, v in headers.items()
        }
        print(f"  [Gemini] POST {self._config.endpoint}")
        print(f"  [Gemini] Request headers: {json.dumps(logged_headers)}")
        print(f"  [Gemini] Request payload:\n{json.dumps(payload, indent=2, ensure_ascii=False)}")

        response = await http.post(self._config.endpoint, headers=headers, json=payload)
        resp_headers = dict(response.headers)
        print(f"  [Gemini] Response status: {response.status_code}")
        print(f"  [Gemini] Response headers: {json.dumps(resp_headers)}")
        if response.status_code >= 400:
            print(f"  [Gemini] Response error body: {response.text}")
            raise GeminiAPIError(
                f"Gemini API error {response.status_code}: {response.text}"
            )

        data = response.json()
        print(
            f"  [Gemini] Response body:\n{json.dumps(data, indent=2, ensure_ascii=False)}"
        )
        candidates = data.get("candidates") if isinstance(data, dict) else None
        if not candidates:
            raise GeminiAPIError(f"Unexpected Gemini API response: {response.text}")

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")
        content = candidate.get("content") or {}
        parts = content.get("parts") or []

        text_parts: list[str] = []
        requests: list[ToolCallRequest] = []
        for idx, part in enumerate(parts, start=1):
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                text_parts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"] or {}
                requests.append(
                    ToolCallRequest(
                        call_id=fc.get("id") or f"call_{idx}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args"),
                    )
                )

        model_message = {
            "role": content.get("role", "model"),
            "parts": parts,
        }
        return ProviderTurnResult(
            finish_reason=finish_reason,
            assistant_text="\n".join(text_parts) if text_parts else None,
            tool_calls=tuple(requests),
            raw_message=model_message,
        )

    def append_tool_results(
        self,
        messages: dict[str, Any],
        turn_result: ProviderTurnResult,
        tool_results: list[ToolExecutionResult],
    ) -> None:
        """Append the model turn and user functionResponse parts to contents."""
        contents: list[dict[str, Any]] = messages["contents"]
        if turn_result.raw_message is not None:
            contents.append(turn_result.raw_message)

        response_parts = [
            {
                "functionResponse": {
                    "name": result.name,
                    "response": {"result": result.output},
                }
            }
            for result in tool_results
        ]
        contents.append({"role": "user", "parts": response_parts})


async def run_demo(prompt: str) -> None:
    """Load configuration and execute the Gemini <-> Cipher MCP demo."""
    load_repo_env()
    client_config = ClientConfig.from_env(prompt=prompt)
    gemini_config = GeminiConfig.from_env()
    adapter = GeminiAdapter(gemini_config)

    await run_mcp_demo(
        config=client_config,
        adapter=adapter,
        provider_label="Gemini",
        config_lines=[
            ("GEMINI_API_URL", gemini_config.endpoint),
            ("GEMINI_API_MODEL", gemini_config.model),
            ("GEMINI_API_KEY", mask_secret(gemini_config.api_key)),
        ],
    )


def main() -> None:
    """CLI entrypoint for the Gemini MCP client."""
    run_cli(run_demo)


if __name__ == "__main__":
    main()
