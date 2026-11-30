# seminar-cipher-mcp

MCP server (`mcp >= 2.0`) cung cấp 2 tool mã hóa / giải mã văn bản bằng `AES-256-GCM + scrypt` qua `streamable-http` (`/mcp`).

## Cài đặt & chạy

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PORT=10000 python server.py
```

Biến môi trường hỗ trợ:
- `HOST` (mặc định `0.0.0.0`)
- `PORT` (mặc định `10000`, hợp lệ `1..65535`)

## Chạy test

```bash
python -m unittest -v test_server.py
```
