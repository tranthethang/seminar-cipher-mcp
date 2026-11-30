# CLAUDE.md

@AGENTS.md

This file provides guidance to Claude Code when working with code in this repository. All rules in [AGENTS.md](./AGENTS.md) apply strictly.

## Key Rules Summary

- **English Only**: Use English exclusively for all code, comments, docstrings, error messages, tests, and documentation.
- **No Hardcoding**: Load runtime settings (host, port, server name, transport, limits, etc.) from environment variables via a typed configuration class; use `Final` named constants for protocol/wire-format parameters.
- **Python Best Practices**: Full type annotations, explicit custom exceptions (no string-matching on error messages), clean separation of config/crypto/MCP layers, PEP 257 English docstrings, and `unittest` verification after every change.

## Common Commands

```bash
# Run tests
.venv/bin/python -m unittest -v test_server.py

# Run server
PORT=10000 .venv/bin/python server.py
```
