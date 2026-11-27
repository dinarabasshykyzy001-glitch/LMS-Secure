"""Постквантовый защищённый канал для LMS (модель рукопожатия TLS 1.3).

Реализует три режима обмена ключами:
  * classic — X25519 (ECDHE), как в сегодняшнем TLS 1.3;
  * pq      — ML-KEM-768 (FIPS 203);
  * hybrid  — X25519 + ML-KEM-768 (как группа X25519MLKEM768 в TLS 1.3,
              используемая Chrome, Firefox, Cloudflare); секрет стоек,
              пока не взломан хотя бы один из двух алгоритмов.
Аутентификация сервера: Ed25519 / RSA-2048 (классика) или ML-DSA-65 (FIPS 204).
Сеансовые ключи: HKDF-SHA384 от общих секретов и хэша транскрипта,
шифрование записей — AES-256-GCM.

Это исследовательская модель рукопожатия для экспериментов (скорость,
размер сообщений). В рабочей LMS тот же режим включается на уровне
веб-сервера — см. deploy/nginx_pq.conf.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa, mlkem, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

KEX_MODES = ("classic", "pq", "hybrid")
SIG_MODES = ("rsa2048", "ed25519", "mldsa65")


# ----------------------------------------------------------- идентичность сервера
class ServerIdentity:
    def __init__(self, sig="mldsa65"):
        self.sig = sig
        if sig == "rsa2048":
            self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        elif sig == "ed25519":
            self.key = ed25519.Ed25519PrivateKey.generate()
        elif sig == "mldsa65":
            self.key = mldsa.MLDSA65PrivateKey.generate()
        else:
            raise ValueError(sig)
        self.public = self.key.public_key()

    def public_bytes(self) -> bytes:
        if self.sig == "rsa2048":
            return self.public.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        return self.public.public_bytes_raw()

    def sign(self, data: bytes) -> bytes:
        if self.sig == "rsa2048":
            return self.key.sign(data, padding.PSS(padding.MGF1(hashes.SHA256()), 32), hashes.SHA256())
        return self.key.sign(data)


def verify_signature(sig_mode, public, signature, data):
    if sig_mode == "rsa2048":
        public.verify(signature, data, padding.PSS(padding.MGF1(hashes.SHA256()), 32), hashes.SHA256())
    else:
        public.verify(signature, data)   # исключение при подделке


# ----------------------------------------------------------- сообщения
def _pack(*parts: bytes) -> bytes:
    return b"".join(struct.pack(">I", len(p)) + p for p in parts)


def _unpack(buf: bytes):
    out, i = [], 0
    while i < len(buf):
        (n,) = struct.unpack(">I", buf[i:i + 4])
        out.append(buf[i + 4:i + 4 + n])
        i += 4 + n
    return out


def _derive(secret: bytes, transcript: bytes):
    h = hashes.Hash(hashes.SHA384())
    h.update(transcript)
    th = h.finalize()
    okm = HKDF(hashes.SHA384(), length=64, salt=th, info=b"lms-pq-channel v1").derive(secret)
    return okm[:32], okm[32:]          # client→server, server→client


@dataclass
class ClientState:
    mode: str
    nonce: bytes
    x_priv: object = None
    k_priv: object = None
    hello: bytes = b""


def client_hello(mode="hybrid"):
    st = ClientState(mode, os.urandom(32))
    x_pub = k_pub = b""
    if mode in ("classic", "hybrid"):
        st.x_priv = x25519.X25519PrivateKey.generate()
        x_pub = st.x_priv.public_key().public_bytes_raw()
    if mode in ("pq", "hybrid"):
        st.k_priv = mlkem.MLKEM768PrivateKey.generate()
        k_pub = st.k_priv.public_key().public_bytes_raw()
    st.hello = _pack(mode.encode(), st.nonce, x_pub, k_pub)
    return st, st.hello


def server_respond(hello: bytes, identity: ServerIdentity):
    mode_b, c_nonce, x_pub, k_pub = _unpack(hello)
    mode = mode_b.decode()
    s_nonce = os.urandom(32)
    secrets_, x_srv, ct = [], b"", b""
    if mode in ("pq", "hybrid"):
        ss, ct = mlkem.MLKEM768PublicKey.from_public_bytes(k_pub).encapsulate()
        secrets_.append(ss)
    if mode in ("classic", "hybrid"):
        x = x25519.X25519PrivateKey.generate()
        x_srv = x.public_key().public_bytes_raw()
        secrets_.append(x.exchange(x25519.X25519PublicKey.from_public_bytes(x_pub)))
    body = _pack(s_nonce, x_srv, ct)
    transcript = hello + body
    signature = identity.sign(transcript)
    k_c2s, k_s2c = _derive(b"".join(secrets_), transcript)
    msg = _pack(body, identity.sig.encode(), identity.public_bytes(), signature)
    return SecureChannel(send_key=k_s2c, recv_key=k_c2s), msg


def client_finish(st: ClientState, msg: bytes, trusted_server_public):
    body, sig_mode_b, _pub_bytes, signature = _unpack(msg)
    s_nonce, x_srv, ct = _unpack(body)
    transcript = st.hello + body
    # сервер аутентифицируется ключом, которому клиент доверяет заранее (как сертификат)
    verify_signature(sig_mode_b.decode(), trusted_server_public, signature, transcript)
    secrets_ = []
    if st.mode in ("pq", "hybrid"):
        secrets_.append(st.k_priv.decapsulate(ct))
    if st.mode in ("classic", "hybrid"):
        secrets_.append(st.x_priv.exchange(x25519.X25519PublicKey.from_public_bytes(x_srv)))
    k_c2s, k_s2c = _derive(b"".join(secrets_), transcript)
    return SecureChannel(send_key=k_c2s, recv_key=k_s2c)


class SecureChannel:
    """Защищённые записи: AES-256-GCM, счётчик в nonce защищает от повторов и перестановок."""

    def __init__(self, send_key, recv_key):
        self._s, self._r = AESGCM(send_key), AESGCM(recv_key)
        self._sn = self._rn = 0

    def seal(self, data: bytes, aad=b"") -> bytes:
        nonce = struct.pack(">IQ", 0, self._sn)
        self._sn += 1
        return self._s.encrypt(nonce, data, aad)

    def open(self, record: bytes, aad=b"") -> bytes:
        nonce = struct.pack(">IQ", 0, self._rn)
        self._rn += 1
        return self._r.decrypt(nonce, record, aad)


def handshake(mode="hybrid", identity: ServerIdentity | None = None):
    """Полное рукопожатие; возвращает (клиентский канал, серверный канал, байты на проводе)."""
    identity = identity or ServerIdentity()
    st, hello = client_hello(mode)
    srv, resp = server_respond(hello, identity)
    cli = client_finish(st, resp, identity.public)
    return cli, srv, {"client_hello": len(hello), "server_hello": len(resp)}


# ----------------------------------------------------------- шифрование данных «в покое»
def envelope_encrypt(recipient_pub: mlkem.MLKEM768PublicKey, plaintext: bytes, aad=b"") -> bytes:
    """Конвертное шифрование персональных данных (оценки, ПДн) ключом ML-KEM-768."""
    ss, ct = recipient_pub.encapsulate()
    key = HKDF(hashes.SHA256(), 32, None, b"lms-envelope").derive(ss)
    nonce = os.urandom(12)
    return _pack(ct, nonce, AESGCM(key).encrypt(nonce, plaintext, aad))


def envelope_decrypt(recipient_priv: mlkem.MLKEM768PrivateKey, blob: bytes, aad=b"") -> bytes:
    ct, nonce, data = _unpack(blob)
    key = HKDF(hashes.SHA256(), 32, None, b"lms-envelope").derive(recipient_priv.decapsulate(ct))
    return AESGCM(key).decrypt(nonce, data, aad)


AEADS = {"AES-256-GCM": lambda: AESGCM(os.urandom(32)), "ChaCha20-Poly1305": lambda: ChaCha20Poly1305(os.urandom(32))}
