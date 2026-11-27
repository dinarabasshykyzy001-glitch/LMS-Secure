"""TOTP (RFC 6238) и HOTP (RFC 4226) без внешних зависимостей.

Совместим с Google Authenticator, Microsoft Authenticator, FreeOTP и др.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote


def random_secret(nbytes=20) -> str:
    return base64.b32encode(secrets.token_bytes(nbytes)).decode().rstrip("=")


def _key(secret_b32: str) -> bytes:
    s = secret_b32.upper()
    return base64.b32decode(s + "=" * (-len(s) % 8))


def hotp(key: bytes, counter: int, digits=6, algo=hashlib.sha1) -> str:
    mac = hmac.new(key, struct.pack(">Q", counter), algo).digest()
    off = mac[-1] & 0x0F
    code = (struct.unpack(">I", mac[off:off + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def totp(secret_b32: str, t: float | None = None, step=30, digits=6) -> str:
    t = time.time() if t is None else t
    return hotp(_key(secret_b32), int(t // step), digits)


def verify(secret_b32: str, code: str, t: float | None = None, step=30, window=1, used: set | None = None) -> bool:
    """Проверка кода с допуском ±window шагов и защитой от повторного использования."""
    t = time.time() if t is None else t
    key = _key(secret_b32)
    ctr = int(t // step)
    for d in range(-window, window + 1):
        if hmac.compare_digest(hotp(key, ctr + d), str(code).strip()):
            if used is not None:
                if (ctr + d) in used:
                    return False
                used.add(ctr + d)
            return True
    return False


def provisioning_uri(secret_b32: str, account: str, issuer="LMS-Secure") -> str:
    """URI для QR-кода приложения-аутентификатора."""
    return f"otpauth://totp/{quote(issuer)}:{quote(account)}?secret={secret_b32}&issuer={quote(issuer)}&digits=6&period=30"
