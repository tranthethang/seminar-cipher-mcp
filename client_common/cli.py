"""Shared CLI entrypoint and exception formatting helpers for MCP clients."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Coroutine
from typing import Any

from client_common.config import DEFAULT_PROMPT


def format_exception(exc: BaseException) -> list[str]:
    """Flatten ExceptionGroup / BaseExceptionGroup into readable leaf error messages."""
    if isinstance(exc, BaseExceptionGroup):
        lines: list[str] = []
        for sub in exc.exceptions:
            lines.extend(format_exception(sub))
        return lines
    return [f"{type(exc).__name__}: {exc}"]


def run_cli(
    demo_coro_factory: Callable[[str], Coroutine[Any, Any, Any]],
    default_prompt: str = DEFAULT_PROMPT,
) -> None:
    """Parse CLI prompt arguments, execute the async demo, and handle errors cleanly."""
    prompt = " ".join(sys.argv[1:]).strip() or default_prompt
    try:
        asyncio.run(demo_coro_factory(prompt))
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except BaseException as exc:
        for msg in format_exception(exc):
            print(f"\n[ERROR] {msg}", file=sys.stderr)
        sys.exit(1)
