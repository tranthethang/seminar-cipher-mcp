# AGENTS.md

Guidelines and coding standards for AI agents and contributors working in this repository.

## 1. Language Policy

- **English Only**: English MUST be the sole language used across the entire codebase, including:
  - Source code identifiers, variables, functions, classes, and module names
  - Comments and docstrings
  - Error messages, log messages, and user-facing tool responses
  - Test names, fixtures, and assertions
  - Documentation (`README.md`, `AGENTS.md`, `CLAUDE.md`, etc.)
- Do not introduce non-English text anywhere in the repository.

## 2. Configuration & No Hardcoding

- **Never hardcode** runtime, environment, or operational values (hosts, ports, transport modes, server names, size limits, timeouts, secrets, or credentials) inside business logic or entrypoints.
- Centralize configuration in a typed, immutable configuration object (e.g., `@dataclass(frozen=True)`) loaded from environment variables with explicit defaults and validation at startup.
- Define cryptographic and wire-format constants (e.g., protocol version, key/salt/nonce/tag lengths, algorithm identifiers) as `typing.Final` module-level constants with clear names—never as inline magic numbers or literals.

## 3. Python Coding Standards

- **Type Annotations**: Use modern Python 3.10+ type hints (`str | None`, `dict[str, str]`, `Final`, etc.) on all function signatures, class attributes, and return types.
- **Explicit Exceptions**: Define domain-specific exception classes rather than raising generic `ValueError` or inspecting exception message strings with substring checks.
- **Validation at Boundaries**: Validate all external inputs (environment variables, passphrases, tokens, plaintext sizes) eagerly at module/tool boundaries and fail fast with clear, actionable English error messages.
- **Separation of Concerns**: Keep configuration parsing, core domain/cryptographic logic, and MCP transport/tool wiring cleanly separated into small, single-purpose functions or classes.
- **Docstrings**: Write concise PEP 257 / Google-style docstrings in English for all modules, classes, and public functions (including MCP tools, as their docstrings serve as tool descriptions).
- **Formatting & Style**: Follow PEP 8 naming conventions (`snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants), keep nesting shallow with early returns, and avoid duplicated logic.
- **Security**:
  - Never log or expose passphrases, derived keys, or raw cryptographic secrets in error messages.
  - Use `secrets` for cryptographic randomness and strict validation (`validate=True` for base64 decoding).
  - Run CPU-bound key derivation/crypto off the async event loop (e.g., via `anyio.to_thread.run_sync`).

## 4. Testing

- Keep unit tests in `test_*.py` using `unittest` / `unittest.IsolatedAsyncioTestCase`.
- Cover normal paths, boundary conditions, invalid inputs, configuration parsing, and tampered/corrupted payloads.
- Always run the full test suite (`python -m unittest -v test_server.py`) after making changes and ensure all tests pass.
