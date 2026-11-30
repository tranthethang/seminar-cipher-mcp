import base64
import unittest

from mcp.server.mcpserver.exceptions import ToolError

import server


class TestParsePort(unittest.TestCase):
    def test_default_when_none_or_blank(self):
        self.assertEqual(server._parse_port(None), 10000)
        self.assertEqual(server._parse_port(""), 10000)
        self.assertEqual(server._parse_port("   "), 10000)

    def test_valid_port(self):
        self.assertEqual(server._parse_port("8080"), 8080)
        self.assertEqual(server._parse_port(" 443 "), 443)

    def test_invalid_port(self):
        for bad in ("abc", "0", "-1", "65536"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    server._parse_port(bad)


class TestCipherTools(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip_unicode_and_empty_plaintext(self):
        for text in ("", "Xin chào MCP 🔐", "line1\nline2"):
            with self.subTest(text=text):
                enc = await server.encrypt_text(text, "strong-passphrase")
                self.assertEqual(enc["algorithm"], server.ALGORITHM_NAME)
                dec = await server.decrypt_text(f"  {enc['token']}\n", "strong-passphrase")
                self.assertEqual(dec, {"plaintext": text})

    async def test_wrong_passphrase_raises_tool_error(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(enc["token"], "wrong-pass")
        self.assertIn("sai passphrase", str(ctx.exception))

    async def test_tampered_token_raises_tool_error(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        raw = bytearray(base64.urlsafe_b64decode(enc["token"]))
        raw[-1] ^= 0xFF
        tampered = base64.urlsafe_b64encode(bytes(raw)).decode("ascii")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(tampered, "correct-pass")
        self.assertIn("sai passphrase", str(ctx.exception))

    async def test_tampered_version_raises_invalid_token(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        raw = bytearray(base64.urlsafe_b64decode(enc["token"]))
        raw[0] = 2
        bad_ver = base64.urlsafe_b64encode(bytes(raw)).decode("ascii")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(bad_ver, "correct-pass")
        self.assertEqual(str(ctx.exception), "Token không hợp lệ.")

    async def test_strict_base64_rejects_garbage_chars(self):
        enc = await server.encrypt_text("secret", "correct-pass")
        with self.assertRaises(ToolError) as ctx:
            await server.decrypt_text(enc["token"] + "!", "correct-pass")
        self.assertEqual(str(ctx.exception), "Token không hợp lệ.")

    async def test_empty_passphrase_rejected(self):
        with self.assertRaises(ToolError):
            await server.encrypt_text("secret", "")
        with self.assertRaises(ToolError):
            await server.decrypt_text("AAAA", "")


if __name__ == "__main__":
    unittest.main()
