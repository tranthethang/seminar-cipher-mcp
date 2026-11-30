import base64
import binascii
import os
import secrets

import anyio
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ALGORITHM_NAME = "AES-256-GCM + scrypt"

VERSION = b"\x01"
VERSION_LEN = len(VERSION)
SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
HEADER_LEN = VERSION_LEN + SALT_LEN + NONCE_LEN
MIN_TOKEN_BYTES = HEADER_LEN + TAG_LEN

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LEN = 32

MAX_PLAINTEXT_BYTES = 1_000_000
MAX_TOKEN_CHARS = 2_000_000

mcp = MCPServer("cipher-service")


def _parse_port(raw: str | None, default: int = 10000) -> int:
    """Parse and validate TCP port from environment variable."""
    if raw is None or not raw.strip():
        return default
    try:
        port = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"PORT không hợp lệ: {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"PORT phải nằm trong khoảng 1..65535, nhận được: {port}")
    return port


def _validate_passphrase(passphrase: str) -> None:
    if not passphrase:
        raise ValueError("Passphrase không được để trống.")


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    kdf = Scrypt(salt=salt, length=KEY_LEN, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    return kdf.derive(passphrase.encode("utf-8"))


def _encrypt_sync(plaintext: str, passphrase: str) -> str:
    _validate_passphrase(passphrase)
    plaintext_bytes = plaintext.encode("utf-8")
    if len(plaintext_bytes) > MAX_PLAINTEXT_BYTES:
        raise ValueError(f"Văn bản vượt quá giới hạn {MAX_PLAINTEXT_BYTES} bytes.")

    salt = secrets.token_bytes(SALT_LEN)
    nonce = secrets.token_bytes(NONCE_LEN)
    key = _derive_key(passphrase, salt)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext_bytes, VERSION)
    return base64.urlsafe_b64encode(VERSION + salt + nonce + ciphertext).decode("ascii")


def _decrypt_sync(token: str, passphrase: str) -> str:
    _validate_passphrase(passphrase)
    stripped = token.strip()
    if not stripped or len(stripped) > MAX_TOKEN_CHARS:
        raise ValueError("Token không hợp lệ.")

    # validate=True prevents silently stripping non-base64 characters.
    raw = base64.b64decode(stripped.encode("ascii"), altchars=b"-_", validate=True)
    if len(raw) < MIN_TOKEN_BYTES or raw[:VERSION_LEN] != VERSION:
        raise ValueError("Token không hợp lệ.")

    salt = raw[VERSION_LEN : VERSION_LEN + SALT_LEN]
    nonce = raw[VERSION_LEN + SALT_LEN : HEADER_LEN]
    ciphertext = raw[HEADER_LEN:]
    key = _derive_key(passphrase, salt)
    plaintext = AESGCM(key).decrypt(nonce, ciphertext, VERSION)
    return plaintext.decode("utf-8")


@mcp.tool()
async def encrypt_text(plaintext: str, passphrase: str) -> dict[str, str]:
    """Mã hóa văn bản bằng AES-256-GCM với khóa sinh từ passphrase (scrypt).
    Trả về token dạng base64url, dùng nguyên văn token này để giải mã."""
    try:
        token = await anyio.to_thread.run_sync(_encrypt_sync, plaintext, passphrase)
        return {"algorithm": ALGORITHM_NAME, "token": token}
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
async def decrypt_text(token: str, passphrase: str) -> dict[str, str]:
    """Giải mã token do encrypt_text tạo ra, bằng đúng passphrase đã dùng khi mã hóa."""
    try:
        plaintext = await anyio.to_thread.run_sync(_decrypt_sync, token, passphrase)
        return {"plaintext": plaintext}
    except InvalidTag as exc:
        raise ToolError("Giải mã thất bại: sai passphrase hoặc token đã bị chỉnh sửa.") from exc
    except (ValueError, binascii.Error, UnicodeError) as exc:
        msg = str(exc) if "Passphrase" in str(exc) else "Token không hợp lệ."
        raise ToolError(msg) from exc


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = _parse_port(os.getenv("PORT"))
    mcp.run(
        transport="streamable-http",
        host=host,
        port=port,
        stateless_http=True,
    )


if __name__ == "__main__":
    main()
