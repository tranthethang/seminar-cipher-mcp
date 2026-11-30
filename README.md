# seminar-cipher-mcp

An MCP server (`mcp >= 2.0`) providing authenticated symmetric text encryption and decryption (`AES-256-GCM + scrypt`) over `streamable-http` (`/mcp`).

## Setup & Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PORT=10000 python server.py
```

Supported environment variables:

- `MCP_SERVER_NAME` (default `cipher-service`)
- `HOST` (default `0.0.0.0`)
- `PORT` (default `10000`, valid range `1..65535`)
- `MCP_TRANSPORT` (default `streamable-http`)
- `MCP_STATELESS_HTTP` (default `true`)
- `MAX_PLAINTEXT_BYTES` (default `1000000`)
- `MAX_TOKEN_CHARS` (default `2000000`)
- `SCRYPT_N` (default `16384`), `SCRYPT_R` (default `8`), `SCRYPT_P` (default `1`)

## Running Tests

```bash
python -m unittest -v test_server.py
```
