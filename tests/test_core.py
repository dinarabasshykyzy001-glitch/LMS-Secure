"""Модульные тесты: криптография, TOTP, признаки UEBA, загрузчики датасетов."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lmssec.auth import passwords, totp  # noqa: E402
from lmssec.auth.policy import ALLOW, BLOCK, STEP_UP, decide  # noqa: E402
from lmssec.crypto import pq_channel as pq  # noqa: E402
from lmssec.data import adapters, generator  # noqa: E402
from lmssec.ueba.features import FEATURES, build_baselines, extract  # noqa: E402


# ---------- TOTP: эталонные векторы RFC 6238 (SHA-1, 8 цифр)
@pytest.mark.parametrize("t,code", [(59, "94287082"), (1111111109, "07081804"), (1234567890, "89005924"),
                                    (2000000000, "69279037")])
def test_totp_rfc6238(t, code):
    key = b"12345678901234567890"
    assert totp.hotp(key, t // 30, digits=8) == code


def test_totp_verify_and_replay():
    s = totp.random_secret()
    used = set()
    c = totp.totp(s, t=1_000_000)
    assert totp.verify(s, c, t=1_000_000, used=used)
    assert not totp.verify(s, c, t=1_000_000, used=used)      # повторное использование
    assert not totp.verify(s, "000000" if c != "000000" else "111111", t=1_000_000)


def test_passwords():
    h = passwords.hash_password("Secret#1")
    assert passwords.check_password("Secret#1", h) and not passwords.check_password("secret#1", h)


def test_policy():
    assert decide(10).action == ALLOW
    assert decide(55).action == STEP_UP
    assert decide(90).incident
    assert decide(5, recent_fails=5).action == BLOCK
    assert decide(5, role="teacher").action == STEP_UP


# ---------- постквантовый канал
@pytest.mark.parametrize("mode", pq.KEX_MODES)
@pytest.mark.parametrize("sig", pq.SIG_MODES)
def test_handshake(mode, sig):
    cli, srv, sizes = pq.handshake(mode, pq.ServerIdentity(sig))
    rec = cli.seal(b"grade=95", b"hdr")
    assert srv.open(rec, b"hdr") == b"grade=95"
    assert cli.open(srv.seal(b"ok")) == b"ok"


def test_handshake_rejects_fake_server():
    real, fake = pq.ServerIdentity("mldsa65"), pq.ServerIdentity("mldsa65")
    st, hello = pq.client_hello("hybrid")
    _, resp = pq.server_respond(hello, fake)
    with pytest.raises(Exception):
        pq.client_finish(st, resp, real.public)


def test_tampered_record():
    cli, srv, _ = pq.handshake("hybrid")
    rec = bytearray(cli.seal(b"data"))
    rec[0] ^= 1
    with pytest.raises(Exception):
        srv.open(bytes(rec))


def test_envelope():
    from cryptography.hazmat.primitives.asymmetric import mlkem
    k = mlkem.MLKEM768PrivateKey.generate()
    assert pq.envelope_decrypt(k, pq.envelope_encrypt(k.public_key(), b"PII")) == b"PII"


# ---------- данные и признаки
def test_generator_and_features():
    ev, _ = generator.generate(n_users=60, n_days=40)
    assert ev.label.sum() > 0
    assert ev[ev.ts < pd.Timestamp("2026-10-01")].label.sum() == 0   # атаки только в тестовом периоде
    base = build_baselines(ev[ev.ts < pd.Timestamp("2026-09-11")])
    f = extract(ev, base)
    assert set(FEATURES) <= set(f.columns)
    assert not f[FEATURES].isna().any().any()


def test_adapters(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "oulad").mkdir()
    pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J", "id_student": rng.integers(1, 20, 500),
                  "id_site": rng.integers(1, 50, 500), "date": rng.integers(-5, 40, 500),
                  "sum_click": rng.integers(1, 10, 500)}).to_csv(tmp_path / "oulad" / "studentVle.csv", index=False)
    (tmp_path / "ednet" / "KT1").mkdir(parents=True)
    for u in (1, 2):
        pd.DataFrame({"timestamp": 1_565_000_000_000 + np.cumsum(rng.integers(10_000, 90_000, 200)) + np.arange(200) // 10 * 86_400_000,
                      "solving_id": range(200), "question_id": [f"q{i}" for i in rng.integers(1, 30, 200)],
                      "user_answer": rng.choice(list("abcd"), 200), "elapsed_time": rng.integers(5000, 60000, 200)}
                     ).to_csv(tmp_path / "ednet" / "KT1" / f"u{u}.csv", index=False)
    pd.DataFrame({"question_id": [f"q{i}" for i in range(1, 30)], "correct_answer": "a"}).to_csv(
        tmp_path / "ednet" / "questions.csv", index=False)
    (tmp_path / "assistments").mkdir()
    pd.DataFrame({"order_id": range(2000), "user_id": rng.integers(1, 15, 2000), "problem_id": rng.integers(1, 80, 2000),
                  "correct": rng.integers(0, 2, 2000), "ms_first_response": rng.integers(2000, 90000, 2000)}
                 ).to_csv(tmp_path / "assistments" / "skill_builder.csv", index=False)
    loaded = dict(adapters.load_available(tmp_path))
    assert set(loaded) == {"OULAD", "EdNet", "ASSISTments"}
    for name, df in loaded.items():
        assert {"login", "logout"} <= set(df.action)
        ev, te = generator.inject_attacks(df)
        assert ev.label.sum() > 0 and ev[ev.ts < te].label.sum() == 0, name


def test_i18n_complete():
    """Каждый ключ словаря есть на обоих языках, причины переводятся."""
    from lmssec import i18n
    for k, (kk, ru) in i18n.S.items():
        assert kk.strip() and ru.strip(), k
    assert "әдеттен тыс уақыт" in i18n.reason("f:hour_dev:+8.6", "kk")
    assert "необычное время (+8,6σ)" == i18n.reason("f:hour_dev:+8.6", "ru")
    assert i18n.reason("r:fails5", "kk") != i18n.reason("r:fails5", "ru")


def test_risk_register(tmp_path):
    from lmssec.risk import register
    pd.DataFrame({"attack_type": ["account_takeover", "bot_scraping"], "Ensemble": [0.9, 0.5], "n": [10, 4]}).to_csv(
        tmp_path / "detection_by_attack.csv", index=False)
    reg, s = register.run(tmp_path, verbose=False)
    assert (reg.R1 <= reg.R0).all() and len(reg) == len(register.THREATS)
    assert 0 < s["reduction"] < 1
    assert (tmp_path / "risk_bars_kk.png").exists() and (tmp_path / "risk_bars_ru.png").exists()
    # меньше обнаружение → больше остаточный риск: цифры зависят от эксперимента
    pd.DataFrame({"attack_type": ["account_takeover", "bot_scraping"], "Ensemble": [0.9, 1.0], "n": [10, 4]}).to_csv(
        tmp_path / "detection_by_attack.csv", index=False)
    assert register.summary(register.build(tmp_path))["R1"] < s["R1"]


def test_stream_aggregate(tmp_path):
    from lmssec.data import stream
    f = stream.make_file(tmp_path / "v.csv", n_rows=50_000, n_users=300)
    acc, rows = stream.aggregate_daily(f, chunksize=7_000)
    full = pd.read_csv(f).groupby(["id_student", "date"]).sum_click.sum()
    assert rows == 50_000 and acc["sum"].sum() == full.sum() and len(acc) == len(full)


def test_https_context(tmp_path):
    import ssl
    from webapp.app import tls_context
    ctx = tls_context(tmp_path)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_3 and (tmp_path / "cert.pem").exists()
