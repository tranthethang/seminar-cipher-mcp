"""MCP server providing authenticated symmetric text encryption and decryption."""

import base64
import binascii
import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import anyio
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

ALGORITHM_NAME: Final[str] = "AES-256-GCM + scrypt"

# Wire format v1: version (1B) || salt (16B) || nonce (12B) || ciphertext || tag (16B)
VERSION: Final[bytes] = b"\x01"
VERSION_LEN: Final[int] = len(VERSION)
SALT_LEN: Final[int] = 16
NONCE_LEN: Final[int] = 12
TAG_LEN: Final[int] = 16
HEADER_LEN: Final[int] = VERSION_LEN + SALT_LEN + NONCE_LEN
MIN_TOKEN_BYTES: Final[int] = HEADER_LEN + TAG_LEN
KEY_LEN: Final[int] = 32

UTF8: Final[str] = "utf-8"
ASCII: Final[str] = "ascii"
BASE64URL_ALTCHARS: Final[bytes] = b"-_"

MIN_PORT: Final[int] = 1
MAX_PORT: Final[int] = 65535

DEFAULT_SERVER_NAME: Final[str] = "cipher-service"
DEFAULT_HOST: Final[str] = "0.0.0.0"
DEFAULT_PORT: Final[int] = 10000
DEFAULT_TRANSPORT: Final[str] = "streamable-http"
DEFAULT_STATELESS_HTTP: Final[bool] = True
DEFAULT_MAX_PLAINTEXT_BYTES: Final[int] = 1_000_000
DEFAULT_MAX_TOKEN_CHARS: Final[int] = 2_000_000
DEFAULT_SCRYPT_N: Final[int] = 2**14
DEFAULT_SCRYPT_R: Final[int] = 8
DEFAULT_SCRYPT_P: Final[int] = 1

ERR_EMPTY_PASSPHRASE: Final[str] = "Passphrase must not be empty."
ERR_INVALID_TOKEN: Final[str] = "Invalid token."
ERR_DECRYPT_FAILED: Final[str] = "Decryption failed: wrong passphrase or tampered token."


class CipherError(ValueError):
    """Base exception for cipher validation and processing errors."""


class PassphraseError(CipherError):
    """Raised when a passphrase fails validation."""


class PlaintextTooLargeError(CipherError):
    """Raised when plaintext exceeds the configured byte limit."""


class InvalidTokenError(CipherError):
    """Raised when an encrypted token is malformed or unsupported."""


def _parse_port(raw: str | None, default: int = DEFAULT_PORT) -> int:
    """Parse and validate a TCP port number from a string."""
    if raw is None or not raw.strip():
        return default
    try:
        port = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid PORT value: {raw!r}") from exc
    if not MIN_PORT <= port <= MAX_PORT:
        raise ValueError(f"PORT must be between {MIN_PORT} and {MAX_PORT}, got: {port}")
    return port


def _parse_positive_int(raw: str | None, default: int, name: str) -> int:
    """Parse and validate a positive integer environment variable."""
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {name} value: {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got: {value}")
    return value


def _parse_bool(raw: str | None, default: bool, name: str) -> bool:
    """Parse a boolean environment variable."""
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_non_empty_str(raw: str | None, default: str) -> str:
    """Return a stripped string if non-empty, otherwise return default."""
    if raw is None or not raw.strip():
        return default
    return raw.strip()


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration for the cipher MCP server."""

    server_name: str = DEFAULT_SERVER_NAME
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    transport: str = DEFAULT_TRANSPORT
    stateless_http: bool = DEFAULT_STATELESS_HTTP
    max_plaintext_bytes: int = DEFAULT_MAX_PLAINTEXT_BYTES
    max_token_chars: int = DEFAULT_MAX_TOKEN_CHARS
    scrypt_n: int = DEFAULT_SCRYPT_N
    scrypt_r: int = DEFAULT_SCRYPT_R
    scrypt_p: int = DEFAULT_SCRYPT_P

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ServerConfig":
        """Build a validated ServerConfig instance from environment variables."""
        source = os.environ if env is None else env
        return cls(
            server_name=_parse_non_empty_str(source.get("MCP_SERVER_NAME"), DEFAULT_SERVER_NAME),
            host=_parse_non_empty_str(source.get("HOST"), DEFAULT_HOST),
            port=_parse_port(source.get("PORT"), DEFAULT_PORT),
            transport=_parse_non_empty_str(source.get("MCP_TRANSPORT"), DEFAULT_TRANSPORT),
            stateless_http=_parse_bool(
                source.get("MCP_STATELESS_HTTP"),
                DEFAULT_STATELESS_HTTP,
                "MCP_STATELESS_HTTP",
            ),
            max_plaintext_bytes=_parse_positive_int(
                source.get("MAX_PLAINTEXT_BYTES"),
                DEFAULT_MAX_PLAINTEXT_BYTES,
                "MAX_PLAINTEXT_BYTES",
            ),
            max_token_chars=_parse_positive_int(
                source.get("MAX_TOKEN_CHARS"),
                DEFAULT_MAX_TOKEN_CHARS,
                "MAX_TOKEN_CHARS",
            ),
            scrypt_n=_parse_positive_int(source.get("SCRYPT_N"), DEFAULT_SCRYPT_N, "SCRYPT_N"),
            scrypt_r=_parse_positive_int(source.get("SCRYPT_R"), DEFAULT_SCRYPT_R, "SCRYPT_R"),
            scrypt_p=_parse_positive_int(source.get("SCRYPT_P"), DEFAULT_SCRYPT_P, "SCRYPT_P"),
        )


CONFIG = ServerConfig.from_env()
mcp = MCPServer(CONFIG.server_name)


def _validate_passphrase(passphrase: str) -> None:
    """Ensure the passphrase is non-empty."""
    if not passphrase:
        raise PassphraseError(ERR_EMPTY_PASSPHRASE)


def _derive_key(passphrase: str, salt: bytes, config: ServerConfig) -> bytes:
    """Derive a symmetric encryption key from a passphrase using scrypt."""
    kdf = Scrypt(
        salt=salt,
        length=KEY_LEN,
        n=config.scrypt_n,
        r=config.scrypt_r,
        p=config.scrypt_p,
    )
    return kdf.derive(passphrase.encode(UTF8))


def encrypt_sync(plaintext: str, passphrase: str, config: ServerConfig = CONFIG) -> str:
    """Encrypt UTF-8 plaintext with AES-256-GCM and a scrypt-derived key."""
    _validate_passphrase(passphrase)
    plaintext_bytes = plaintext.encode(UTF8)
    if len(plaintext_bytes) > config.max_plaintext_bytes:
        raise PlaintextTooLargeError(
            f"Plaintext exceeds maximum allowed size of {config.max_plaintext_bytes} bytes."
        )

    salt = secrets.token_bytes(SALT_LEN)
    nonce = secrets.token_bytes(NONCE_LEN)
    key = _derive_key(passphrase, salt, config)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext_bytes, VERSION)
    return base64.urlsafe_b64encode(VERSION + salt + nonce + ciphertext).decode(ASCII)


def decrypt_sync(token: str, passphrase: str, config: ServerConfig = CONFIG) -> str:
    """Decrypt a base64url token produced by encrypt_sync."""
    _validate_passphrase(passphrase)
    stripped = token.strip()
    if not stripped or len(stripped) > config.max_token_chars:
        raise InvalidTokenError(ERR_INVALID_TOKEN)

    # validate=True prevents silently ignoring non-base64 characters.
    raw = base64.b64decode(stripped.encode(ASCII), altchars=BASE64URL_ALTCHARS, validate=True)
    if len(raw) < MIN_TOKEN_BYTES or raw[:VERSION_LEN] != VERSION:
        raise InvalidTokenError(ERR_INVALID_TOKEN)

    salt = raw[VERSION_LEN : VERSION_LEN + SALT_LEN]
    nonce = raw[VERSION_LEN + SALT_LEN : HEADER_LEN]
    ciphertext = raw[HEADER_LEN:]
    key = _derive_key(passphrase, salt, config)
    plaintext = AESGCM(key).decrypt(nonce, ciphertext, VERSION)
    return plaintext.decode(UTF8)


@mcp.tool()
async def encrypt_text(plaintext: str, passphrase: str) -> dict[str, str]:
    """Encrypt text using AES-256-GCM with a key derived from the passphrase via scrypt.

    Returns a base64url-encoded token to be passed verbatim to decrypt_text.
    """
    try:
        token = await anyio.to_thread.run_sync(encrypt_sync, plaintext, passphrase, CONFIG)
        return {"algorithm": ALGORITHM_NAME, "token": token}
    except CipherError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool()
async def decrypt_text(token: str, passphrase: str) -> dict[str, str]:
    """Decrypt a token produced by encrypt_text using the original passphrase."""
    try:
        plaintext = await anyio.to_thread.run_sync(decrypt_sync, token, passphrase, CONFIG)
        return {"plaintext": plaintext}
    except InvalidTag as exc:
        raise ToolError(ERR_DECRYPT_FAILED) from exc
    except CipherError as exc:
        raise ToolError(str(exc)) from exc
    except (binascii.Error, UnicodeError) as exc:
        raise ToolError(ERR_INVALID_TOKEN) from exc


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> Response:
    """Return a lightweight health check response."""
    return JSONResponse({"status": "ok"})


def main() -> None:
    """Start the MCP server using the configured transport and network settings."""
    mcp.run(
        transport=CONFIG.transport,
        host=CONFIG.host,
        port=CONFIG.port,
        stateless_http=CONFIG.stateless_http,
    )


if __name__ == "__main__":
    main()
