"""Unit tests for client_common, client.openai.py, and client.gemini.py."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from client_common import (
    ClientConfig,
    ClientConfigError,
    ProviderTurnResult,
    ToolCallRequest,
    ToolExecutionResult,
    extract_tool_result_text,
    format_exception,
    mask_secret,
    run_mcp_agent_loop,
)

REPO_ROOT = Path(__file__).resolve().parent


def _load_module_from_path(module_name: str, filename: str) -> ModuleType:
    """Load a hyphen/dot-named Python script as an importable module."""
    path = REPO_ROOT / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


client_openai = _load_module_from_path("client_openai", "client.openai.py")
client_gemini = _load_module_from_path("client_gemini", "client.gemini.py")


def _make_fake_tool(
    name: str,
    description: str = "",
    input_schema: dict[str, Any] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        description=description,
        input_schema=input_schema,
    )


class TestClientCommonHelpers(unittest.TestCase):
    """Tests for shared client_common configuration and formatting helpers."""

    def test_mask_secret(self) -> None:
        self.assertEqual(mask_secret(""), "(not set)")
        self.assertEqual(mask_secret("12345678"), "***")
        self.assertEqual(mask_secret("abcd1234wxyz"), "abcd...wxyz")

    def test_client_config_validation(self) -> None:
        with self.assertRaises(ClientConfigError):
            ClientConfig(mcp_url="  ", prompt="hello")
        with self.assertRaises(ClientConfigError):
            ClientConfig(mcp_url="https://example.com/mcp", prompt="  ")
        with self.assertRaises(ClientConfigError):
            ClientConfig(mcp_url="https://example.com/mcp", prompt="hello", max_turns=0)

    def test_extract_tool_result_text(self) -> None:
        text_res = SimpleNamespace(
            content=[SimpleNamespace(text="line1"), SimpleNamespace(text="line2")],
            structured_content=None,
        )
        self.assertEqual(extract_tool_result_text(text_res), "line1\nline2")

        structured_res = SimpleNamespace(
            content=[],
            structured_content={"token": "abc"},
        )
        self.assertEqual(extract_tool_result_text(structured_res), '{"token": "abc"}')

        empty_res = SimpleNamespace(content=[], structured_content=None)
        self.assertEqual(extract_tool_result_text(empty_res), "")

    def test_format_exception_flattens_group(self) -> None:
        group = BaseExceptionGroup(
            "outer",
            [
                ValueError("bad value"),
                BaseExceptionGroup("inner", [RuntimeError("boom")]),
            ],
        )
        self.assertEqual(
            format_exception(group),
            ["ValueError: bad value", "RuntimeError: boom"],
        )


class _FakeAdapter:
    """Minimal ProviderAdapter double for testing run_mcp_agent_loop."""

    def __init__(self, turns: list[ProviderTurnResult]) -> None:
        self._turns = list(turns)
        self.appended: list[tuple[ProviderTurnResult, list[ToolExecutionResult]]] = []

    @property
    def model(self) -> str:
        return "fake-model"

    def convert_tools(self, mcp_tools: list[Any]) -> list[Any]:
        return mcp_tools

    def init_messages(self, prompt: str, system_prompt: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

    async def call_llm(
        self,
        http: Any,
        messages: Any,
        tools: Any,
    ) -> ProviderTurnResult:
        return self._turns.pop(0)

    def append_tool_results(
        self,
        messages: Any,
        turn_result: ProviderTurnResult,
        tool_results: list[ToolExecutionResult],
    ) -> None:
        self.appended.append((turn_result, tool_results))
        messages.append({"role": "tool", "results": [r.output for r in tool_results]})


class TestRunMcpAgentLoop(unittest.IsolatedAsyncioTestCase):
    """Tests for multi-turn agent loop execution."""

    async def test_tool_call_then_final_response(self) -> None:
        session = MagicMock()
        session.call_tool = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(text="encrypted-token")],
                structured_content=None,
                is_error=False,
            )
        )
        adapter = _FakeAdapter(
            [
                ProviderTurnResult(
                    finish_reason="tool_calls",
                    assistant_text=None,
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            name="encrypt_text",
                            arguments='{"plaintext": "hi", "passphrase": "pw"}',
                        ),
                    ),
                ),
                ProviderTurnResult(
                    finish_reason="stop",
                    assistant_text="Done: encrypted-token",
                    tool_calls=(),
                ),
            ]
        )

        result = await run_mcp_agent_loop(
            session=session,
            http=MagicMock(),
            adapter=adapter,
            provider_tools=[],
            prompt="Encrypt hi",
            max_turns=4,
        )

        self.assertEqual(result, "Done: encrypted-token")
        session.call_tool.assert_awaited_once_with(
            "encrypt_text", {"plaintext": "hi", "passphrase": "pw"}
        )
        self.assertEqual(len(adapter.appended), 1)
        self.assertEqual(adapter.appended[0][1][0].output, "encrypted-token")

    async def test_invalid_json_arguments_reports_error(self) -> None:
        session = MagicMock()
        session.call_tool = AsyncMock()
        adapter = _FakeAdapter(
            [
                ProviderTurnResult(
                    finish_reason="tool_calls",
                    assistant_text=None,
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            name="encrypt_text",
                            arguments="{bad json",
                        ),
                    ),
                ),
                ProviderTurnResult(
                    finish_reason="stop",
                    assistant_text="Recovered",
                    tool_calls=(),
                ),
            ]
        )

        result = await run_mcp_agent_loop(
            session=session,
            http=MagicMock(),
            adapter=adapter,
            provider_tools=[],
            prompt="Encrypt hi",
            max_turns=4,
        )

        self.assertEqual(result, "Recovered")
        session.call_tool.assert_not_awaited()
        self.assertTrue(adapter.appended[0][1][0].is_error)
        self.assertIn("Invalid arguments", adapter.appended[0][1][0].output)

    async def test_reaches_max_turns_returns_none(self) -> None:
        session = MagicMock()
        session.call_tool = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(text="ok")],
                structured_content=None,
                is_error=False,
            )
        )
        tool_turn = ProviderTurnResult(
            finish_reason="tool_calls",
            assistant_text=None,
            tool_calls=(ToolCallRequest(call_id="c1", name="ping", arguments={}),),
        )
        adapter = _FakeAdapter([tool_turn, tool_turn])

        result = await run_mcp_agent_loop(
            session=session,
            http=MagicMock(),
            adapter=adapter,
            provider_tools=[],
            prompt="Loop forever",
            max_turns=2,
        )

        self.assertIsNone(result)
        self.assertEqual(len(adapter.appended), 2)


class TestOpenAIClient(unittest.IsolatedAsyncioTestCase):
    """Tests for client.openai.py config, schema mapping, and adapter."""

    def test_resolve_chat_completions_url(self) -> None:
        self.assertEqual(
            client_openai.resolve_chat_completions_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/chat/completions",
        )
        self.assertEqual(
            client_openai.resolve_chat_completions_url(
                "https://proxy.example.com/v1/chat/completions?api-version=1"
            ),
            "https://proxy.example.com/v1/chat/completions?api-version=1",
        )

    def test_mcp_tools_to_openai(self) -> None:
        tools = [
            _make_fake_tool(
                "encrypt_text",
                "Encrypt plaintext",
                {"type": "object", "properties": {"plaintext": {"type": "string"}}},
            )
        ]
        converted = client_openai.mcp_tools_to_openai(tools)
        self.assertEqual(
            converted,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "encrypt_text",
                        "description": "Encrypt plaintext",
                        "parameters": {
                            "type": "object",
                            "properties": {"plaintext": {"type": "string"}},
                        },
                    },
                }
            ],
        )

    async def test_openai_adapter_call_and_append(self) -> None:
        config = client_openai.OpenAIConfig(
            endpoint="https://api.openai.com/v1/chat/completions",
            model="gpt-6-luna",
            api_key="sk-test-secret",
            reasoning_effort="low",
        )
        adapter = client_openai.OpenAIAdapter(config)
        messages = adapter.init_messages("Encrypt hi", "System prompt")
        tools = adapter.convert_tools([_make_fake_tool("encrypt_text", "desc")])

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning": "ignored-extra-key",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "encrypt_text",
                                    "arguments": '{"plaintext": "hi"}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        http = MagicMock()
        http.post = AsyncMock(return_value=mock_response)

        turn_result = await adapter.call_llm(http, messages, tools)

        http.post.assert_awaited_once()
        call_kwargs = http.post.call_args.kwargs
        self.assertEqual(
            call_kwargs["headers"]["Authorization"], "Bearer sk-test-secret"
        )
        self.assertEqual(call_kwargs["json"]["reasoning_effort"], "low")
        self.assertEqual(call_kwargs["json"]["tool_choice"], "auto")
        self.assertEqual(turn_result.finish_reason, "tool_calls")
        self.assertEqual(len(turn_result.tool_calls), 1)
        self.assertEqual(turn_result.tool_calls[0].name, "encrypt_text")
        self.assertNotIn("reasoning", turn_result.raw_message)

        adapter.append_tool_results(
            messages,
            turn_result,
            [ToolExecutionResult(call_id="call_1", name="encrypt_text", output="tok")],
        )
        self.assertEqual(messages[-1], {"role": "tool", "tool_call_id": "call_1", "content": "tok"})

    async def test_openai_adapter_http_error(self) -> None:
        config = client_openai.OpenAIConfig(
            endpoint="https://api.openai.com/v1/chat/completions",
            model="gpt-6-luna",
            api_key="",
        )
        adapter = client_openai.OpenAIAdapter(config)
        mock_response = MagicMock(status_code=401, text="Unauthorized")
        http = MagicMock()
        http.post = AsyncMock(return_value=mock_response)

        with self.assertRaises(client_openai.OpenAIAPIError):
            await adapter.call_llm(http, [], [])


class TestGeminiClient(unittest.IsolatedAsyncioTestCase):
    """Tests for client.gemini.py config, schema mapping, and adapter."""

    def test_resolve_generate_content_url(self) -> None:
        self.assertEqual(
            client_gemini.resolve_generate_content_url(
                "https://generativelanguage.googleapis.com/v1beta",
                "gemini-3.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        )
        self.assertEqual(
            client_gemini.resolve_generate_content_url(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?alt=json",
                "gemini-3.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?alt=json",
        )

    def test_gemini_config_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            cfg = client_gemini.GeminiConfig.from_env()
        self.assertEqual(cfg.model, "gemini-3.5-flash-lite")
        self.assertEqual(
            cfg.endpoint,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        )
        self.assertEqual(cfg.api_key, "")

    def test_mcp_tools_to_gemini_uses_parameters_json_schema(self) -> None:
        tools = [
            _make_fake_tool(
                "decrypt_token",
                "Decrypt token",
                {"type": "object", "properties": {"token": {"type": "string"}}},
            )
        ]
        converted = client_gemini.mcp_tools_to_gemini(tools)
        self.assertEqual(
            converted,
            [
                {
                    "functionDeclarations": [
                        {
                            "name": "decrypt_token",
                            "description": "Decrypt token",
                            "parametersJsonSchema": {
                                "type": "object",
                                "properties": {"token": {"type": "string"}},
                            },
                        }
                    ]
                }
            ],
        )
        self.assertEqual(client_gemini.mcp_tools_to_gemini([]), [])

    async def test_gemini_adapter_call_and_append(self) -> None:
        config = client_gemini.GeminiConfig(
            endpoint="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            model="gemini-3.5-flash-lite",
            api_key="gem-key-1234",
        )
        adapter = client_gemini.GeminiAdapter(config)
        messages = adapter.init_messages("Encrypt hi", "System prompt")
        tools = adapter.convert_tools([_make_fake_tool("encrypt_text", "desc")])

        model_parts = [
            {"text": "Internal thought", "thought": True},
            {
                "functionCall": {
                    "name": "encrypt_text",
                    "args": {"plaintext": "hi"},
                },
                "thoughtSignature": "sig-xyz",
            },
        ]
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "role": "model",
                        "parts": model_parts,
                    },
                }
            ]
        }
        http = MagicMock()
        http.post = AsyncMock(return_value=mock_response)

        turn_result = await adapter.call_llm(http, messages, tools)

        http.post.assert_awaited_once()
        call_kwargs = http.post.call_args.kwargs
        self.assertEqual(call_kwargs["headers"]["x-goog-api-key"], "gem-key-1234")
        self.assertEqual(
            call_kwargs["json"]["systemInstruction"],
            {"parts": [{"text": "System prompt"}]},
        )
        self.assertEqual(turn_result.finish_reason, "STOP")
        self.assertIsNone(turn_result.assistant_text)
        self.assertEqual(len(turn_result.tool_calls), 1)
        self.assertEqual(turn_result.tool_calls[0].name, "encrypt_text")
        self.assertEqual(turn_result.tool_calls[0].arguments, {"plaintext": "hi"})

        adapter.append_tool_results(
            messages,
            turn_result,
            [ToolExecutionResult(call_id="call_1", name="encrypt_text", output="tok")],
        )
        self.assertEqual(
            messages["contents"][-2],
            {"role": "model", "parts": model_parts},
        )
        self.assertEqual(
            messages["contents"][-1],
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "encrypt_text",
                            "response": {"result": "tok"},
                        }
                    }
                ],
            },
        )

    async def test_gemini_adapter_http_error(self) -> None:
        config = client_gemini.GeminiConfig(
            endpoint="https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            model="gemini-3.5-flash-lite",
            api_key="gem-key-1234",
        )
        adapter = client_gemini.GeminiAdapter(config)
        mock_response = MagicMock(status_code=403, text="Forbidden")
        http = MagicMock()
        http.post = AsyncMock(return_value=mock_response)

        with self.assertRaises(client_gemini.GeminiAPIError):
            await adapter.call_llm(http, {"contents": []}, [])


if __name__ == "__main__":
    unittest.main()
