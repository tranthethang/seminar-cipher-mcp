"""Unit tests for the cipher MCP server."""

import base64
import json
import unittest

import httpx2
from mcp.server.mcpserver.exceptions import ToolError

import server


class TestServerConfig(unittest.TestCase):
    def test_port_default_when_none_or_blank(self):
        self.assertEqual(server._parse_port(None), server.DEFAULT_PORT)
        self.assertEqual(server._parse_port(""), server.DEFAULT_PORT)
        self.assertEqual(server._parse_port("   "), server.DEFAULT_PORT)

    def test_valid_port(self):
        self.assertEqual(server._parse_port("8080"), 8080)
        self.assertEqual(server._parse_port(" 443 "), 443)

    def test_invalid_port(self):
        for bad in ("abc", "0", "-1", "65536"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    server._parse_port(bad)

    def test_from_env_defaults_and_overrides(self):
        default_cfg = server.ServerConfig.from_env({})
        self.assertEqual(default_cfg.host, server.DEFAULT_HOST)
        self.assertEqual(default_cfg.port, server.DEFAULT_PORT)
        self.assertEqual(default_cfg.server_name, server.DEFAULT_SERVER_NAME)
        self.assertEqual(default_cfg.transport, server.DEFAULT_TRANSPORT)
        self.assertEqual(default_cfg.stateless_http, server.DEFAULT_STATELESS_HTTP)

        custom_cfg = server.ServerConfig.from_env(
            {
                "MCP_SERVER_NAME": "custom-cipher",
                "HOST": "127.0.0.1",
                "PORT": "9000",
                "MCP_STATELESS_HTTP": "false",
                "MAX_PLAINTEXT_BYTES": "2048",
            }
        )
        self.assertEqual(custom_cfg.server_name, "custom-cipher")
        self.assertEqual(custom_cfg.host, "127.0.0.1")
        self.assertEqual(custom_cfg.port, 9000)
        self.assertFalse(custom_cfg.stateless_http)
        self.assertEqual(custom_cfg.max_plaintext_bytes, 2048)

    def test_invalid_bool_and_positive_int(self):
        with self.assertRaises(ValueError):
            server._parse_bool("maybe", True, "MCP_STATELESS_HTTP")
        with self.assertRaises(ValueError):
            server._parse_positive_int("0", 10, "MAX_PLAINTEXT_BYTES")
        with self.assertRaises(ValueError):
            server._parse_positive_int("not-a-number", 10, "MAX_PLAINTEXT_BYTES")


class TestCipherTools(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip_unicode_and_empty_plaintext(self):
        for text in ("", "Hello, MCP! 🔐 café — naïve", "line1\nline2"):
            with self.subTest(text=text):
                enc = await server.encrypt_text(text, "strong-passphrase")
                self.assertEqual(enc["algorithm"], server.ALGORITHM_NAME)
                dec = await server.decrypt_text(f"  {enc['token']}\n", "strong-passphrase")
                self.assertEqual(dec, {"plaintext": text})

    async def test_wrong_passphrase_raises_tool_error(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(enc["token"], "wrong-pass")
        self.assertEqual(str(ctx.exception), server.ERR_DECRYPT_FAILED)

    async def test_tampered_token_raises_tool_error(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        raw = bytearray(base64.urlsafe_b64decode(enc["token"]))
        raw[-1] ^= 0xFF
        tampered = base64.urlsafe_b64encode(bytes(raw)).decode("ascii")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(tampered, "correct-pass")
        self.assertEqual(str(ctx.exception), server.ERR_DECRYPT_FAILED)

    async def test_tampered_version_raises_invalid_token(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        raw = bytearray(base64.urlsafe_b64decode(enc["token"]))
        raw[0] = 2
        bad_ver = base64.urlsafe_b64encode(bytes(raw)).decode("ascii")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(bad_ver, "correct-pass")
        self.assertEqual(str(ctx.exception), server.ERR_INVALID_TOKEN)

    async def test_strict_base64_rejects_garbage_chars(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(enc["token"] + "!", "correct-pass")
        self.assertEqual(str(ctx.exception), server.ERR_INVALID_TOKEN)

    async def test_empty_passphrase_rejected(self):
        with self.assertRaises(ToolError) as enc_ctx:
            await server.encrypt_text("secret", "")
        self.assertEqual(str(enc_ctx.exception), server.ERR_EMPTY_PASSPHRASE)

        with self.assertRaises(ToolError) as dec_ctx:
            await server.decrypt_text("AAAA", "")
        self.assertEqual(str(dec_ctx.exception), server.ERR_EMPTY_PASSPHRASE)

    def test_plaintext_size_limit_enforced(self):
        small_cfg = server.ServerConfig(max_plaintext_bytes=4)
        with self.assertRaises(server.PlaintextTooLargeError):
            server.encrypt_sync("12345", "correct-pass", small_cfg)


class TestHealthRoute(unittest.IsolatedAsyncioTestCase):
    async def test_health_endpoint_returns_ok(self):
        app = server.mcp.streamable_http_app()
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.content), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
