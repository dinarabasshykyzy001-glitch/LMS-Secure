"""Эксперимент: скорость и накладные расходы постквантового канала (графики kk / ru)."""
from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from cryptography.hazmat.primitives.asymmetric import mlkem, x25519

from .. import config
from ..i18n import LANGS, t
from ..ueba.evaluate import COLORS  # noqa: F401  (общие настройки matplotlib)
from .pq_channel import AEADS, ServerIdentity, envelope_decrypt, envelope_encrypt, handshake, verify_signature

KEX_NAME = {"classic": "X25519", "pq": "ML-KEM-768", "hybrid": "X25519+ML-KEM-768"}
SIG_NAME = {"rsa2048": "RSA-2048", "ed25519": "Ed25519", "mldsa65": "ML-DSA-65"}

# Стойкость (уровни NIST и уязвимость к квантовому компьютеру; справочные значения)
STRENGTH = pd.DataFrame([
    ["RSA-2048", "≈112", "no", "—"],
    ["X25519 (ECDHE)", "≈128", "no", "—"],
    ["Ed25519", "≈128", "no", "—"],
    ["ML-KEM-768 (FIPS 203)", "≈192 (AES-192)", "yes", "3"],
    ["ML-DSA-65 (FIPS 204)", "≈192 (AES-192)", "yes", "3"],
    ["X25519 + ML-KEM-768", "max", "yes", "3"],
    ["AES-256-GCM", "256", "yes (Grover → ≈128)", "5"],
], columns=["algorithm", "classical_bits", "quantum_resistant", "nist_level"])


def _bench(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), statistics.quantiles(ts, n=20)[18]   # медиана и 95-й перцентиль, мс


def run(out: Path = config.RESULTS_DIR, n=300, verbose=True):
    out.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    # 1) примитивы
    xk = x25519.X25519PrivateKey.generate()
    xp = x25519.X25519PrivateKey.generate().public_key()
    kk = mlkem.MLKEM768PrivateKey.generate()
    kp = kk.public_key()
    _, ct = kp.encapsulate()
    prim = []
    for name, fn in [("X25519 keygen", x25519.X25519PrivateKey.generate), ("X25519 exchange", lambda: xk.exchange(xp)),
                     ("ML-KEM-768 keygen", mlkem.MLKEM768PrivateKey.generate),
                     ("ML-KEM-768 encaps", kp.encapsulate), ("ML-KEM-768 decaps", lambda: kk.decapsulate(ct))]:
        med, p95 = _bench(fn, n)
        prim.append({"operation": name, "median_ms": med, "p95_ms": p95})
    for sig in SIG_NAME:
        idt = ServerIdentity(sig)
        msg = os.urandom(512)
        s = idt.sign(msg)
        for name, fn in [("sign", lambda: idt.sign(msg)), ("verify", lambda: verify_signature(sig, idt.public, s, msg))]:
            med, p95 = _bench(fn, n)
            prim.append({"operation": f"{SIG_NAME[sig]} {name}", "median_ms": med, "p95_ms": p95})
    prim = pd.DataFrame(prim)

    # 2) полные рукопожатия
    rows = []
    for sig in SIG_NAME:
        idt = ServerIdentity(sig)
        for mode in KEX_NAME:
            sizes = handshake(mode, idt)[2]
            med, p95 = _bench(lambda: handshake(mode, idt), n)
            rows.append({"kex": KEX_NAME[mode], "sig": SIG_NAME[sig], "median_ms": med, "p95_ms": p95,
                         "client_hello_bytes": sizes["client_hello"], "server_hello_bytes": sizes["server_hello"],
                         "bytes_total": sizes["client_hello"] + sizes["server_hello"],
                         "quantum_safe": "full" if (mode != "classic" and sig == "mldsa65") else
                                         ("confidentiality" if mode != "classic" else "no")})
    hs = pd.DataFrame(rows)

    # 3) пропускная способность шифрования записей (16 КБ — максимальная запись TLS)
    rec = os.urandom(16384)
    thr = []
    for name, mk in AEADS.items():
        a, nonce = mk(), os.urandom(12)
        med, _ = _bench(lambda: a.encrypt(nonce, rec, None), 2000)
        thr.append({"algorithm": name, "MB_per_s": 16384 / (med / 1000) / 1e6})
    thr = pd.DataFrame(thr)

    # 4) конвертное шифрование записи студента
    record = b'{"student_id": 1024, "iin": "XXXXXXXXXXXX", "grades": [90, 85, 77], "email": "s@example.kz"}'
    blob = envelope_encrypt(kp, record)
    assert envelope_decrypt(kk, blob) == record
    env_med, _ = _bench(lambda: envelope_encrypt(kp, record), n)
    env = {"record_bytes": len(record), "encrypted_bytes": len(blob), "encrypt_ms": env_med}

    prim.to_csv(out / "pqc_primitives.csv", index=False, float_format="%.4f")
    hs.to_csv(out / "pqc_handshake.csv", index=False, float_format="%.4f")
    thr.to_csv(out / "pqc_record_throughput.csv", index=False, float_format="%.1f")
    STRENGTH.to_csv(out / "pqc_strength.csv", index=False)
    pd.DataFrame([env]).to_csv(out / "pqc_envelope.csv", index=False, float_format="%.4f")
    for lg in LANGS:
        _plot(hs, out / f"pqc_handshake_{lg}.png", lg)
    log(prim.round(4).to_string(index=False))
    log(hs.round(3).to_string(index=False))
    log(thr.round(1).to_string(index=False))
    log(env)
    return prim, hs, thr, env


def _plot(hs, path, lg):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sigs = list(dict.fromkeys(hs.sig))
    w = 0.26
    for i, k in enumerate(dict.fromkeys(hs.kex)):
        sub = hs[hs.kex == k].set_index("sig").loc[sigs]
        x = [j + (i - 1) * w for j in range(len(sigs))]
        ax[0].bar(x, sub.median_ms, width=w - 0.03, color=COLORS[i], label=k)
        ax[1].bar(x, sub.bytes_total / 1024, width=w - 0.03, color=COLORS[i], label=k)
    for a, ti, yl in [(ax[0], t("ch.hs_time", lg), t("ch.ms", lg)), (ax[1], t("ch.hs_size", lg), t("ch.kb", lg))]:
        a.set_xticks(range(len(sigs)), [f"{t('ch.sig', lg)}: {s}" for s in sigs], fontsize=9)
        a.set(title=ti, ylabel=yl)
        a.legend(fontsize=8, title=t("ch.kex", lg), title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    run()
