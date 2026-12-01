"""Shared configuration, environment loading, and secret masking for MCP clients."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2
from dotenv import load_dotenv

DEFAULT_MCP_URL: Final[str] = "https://cipher-mcp.onrender.com/mcp"
DEFAULT_PROMPT: Final[str] = (
    "Please encrypt the text 'Hello MCP Seminar 2026!' with the passphrase "
    "'my-secret-pass', then decrypt the returned token using the same passphrase "
    "to verify."
)
DEFAULT_SYSTEM_PROMPT: Final[str] = (
    "You are a helpful assistant with access to Cipher MCP tools. "
    "Use the provided tools when asked to encrypt or decrypt text, "
    "and explain the steps clearly."
)
MAX_TURNS: Final[int] = 8
HTTP_TIMEOUT: Final[httpx2.Timeout] = httpx2.Timeout(60.0, connect=15.0)


class ClientConfigError(ValueError):
    """Raised when client configuration values are invalid."""


def load_repo_env(env_path: Path | None = None) -> None:
    """Load environment variables from the repository `.env` file if present."""
    target = env_path if env_path is not None else Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(target if target.exists() else None)


def mask_secret(value: str) -> str:
    """Mask an API key or secret for safe console logging."""
    if not value:
        return "(not set)"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-4:]}"


@dataclass(frozen=True)
class ClientConfig:
    """Immutable shared configuration for an MCP LLM client."""

    mcp_url: str
    prompt: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_turns: int = MAX_TURNS

    def __post_init__(self) -> None:
        if not self.mcp_url.strip():
            raise ClientConfigError("MCP_URL must not be empty.")
        if not self.prompt.strip():
            raise ClientConfigError("Prompt must not be empty.")
        if self.max_turns < 1:
            raise ClientConfigError("max_turns must be at least 1.")

    @classmethod
    def from_env(
        cls,
        prompt: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_turns: int = MAX_TURNS,
    ) -> ClientConfig:
        """Build a ClientConfig from environment variables and an optional prompt."""
        mcp_url = (os.getenv("MCP_URL") or DEFAULT_MCP_URL).strip()
        resolved_prompt = (prompt or "").strip() or DEFAULT_PROMPT
        return cls(
            mcp_url=mcp_url,
            prompt=resolved_prompt,
            system_prompt=system_prompt,
            max_turns=max_turns,
        )
