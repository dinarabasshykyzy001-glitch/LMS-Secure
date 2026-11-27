"""Прототип защищённой LMS: адаптивная MFA + непрерывный UEBA-мониторинг + Security Operations Center.
Интерфейс на двух языках: қазақша / русский (переключатель в шапке).

Запуск:
    python run_all.py              # один раз: обучить модель
    python webapp/app.py           # http://127.0.0.1:5000
    python webapp/app.py --https   # https://127.0.0.1:5000 (TLS 1.3, самоподписанный сертификат)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sqlite3
import sys
import threading
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import (Flask, abort, g, jsonify, redirect, render_template, request, send_from_directory, session,
                   url_for)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lmssec import active, config, i18n  # noqa: E402
from lmssec.auth import passwords, totp  # noqa: E402
from lmssec.auth.policy import BLOCK, STEP_UP, decide  # noqa: E402
from lmssec.data.schema import COLUMNS  # noqa: E402
from lmssec.ueba.features import extract, to_matrix  # noqa: E402

DB = Path(os.environ.get("LMS_DB", ROOT / "webapp" / "lms.db"))
MODEL_ENV = os.environ.get("LMS_MODEL")   # явный путь к модели (используется симуляцией атак)
DEMO = os.environ.get("LMS_DEMO", "1") == "1"   # демонстрационные подсказки (выключить в эксплуатации)

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("LMS_SECRET", secrets.token_hex(32)),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Strict",
    SESSION_COOKIE_SECURE=os.environ.get("LMS_HTTPS", "0") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=2),
    MAX_CONTENT_LENGTH=2 * 1024 ** 3,   # загрузка датасетов до 2 ГБ (studentVle.csv OULAD ≈ 450 МБ)
)

# ------------------------------------------------------------------ модель активного набора данных
MODEL = BUNDLE = DET = BASE = None
DATASET = None          # summary.json активного набора
_STAMP = None
_LOCK = threading.Lock()


def load_model(force=False) -> bool:
    """Загружает модель активного набора; True — если модель сменилась."""
    global MODEL, BUNDLE, DET, BASE, DATASET, _STAMP
    if MODEL_ENV:
        path = Path(MODEL_ENV)
        st = path.stat().st_mtime if path.exists() else 0.0
    else:
        d = active.active_dir()
        path = d / "ueba_model.joblib" if d else None
        st = active.stamp()
    if not force and st == _STAMP:
        return False
    with _LOCK:
        if path is None or not path.exists():
            MODEL = BUNDLE = DET = BASE = DATASET = None
        else:
            MODEL, BUNDLE = path, joblib.load(path)
            DET, BASE = BUNDLE["detector"], BUNDLE["baseline"]
            sm = path.parent / "summary.json"
            DATASET = json.loads(sm.read_text()) | {"slug": path.parent.name} if sm.exists() else None
        changed = _STAMP is not None
        _STAMP = st
    return changed


load_model(force=True)


# ------------------------------------------------------------------ язык
def lang() -> str:
    lg = request.cookies.get("lang", i18n.DEFAULT) if request else i18n.DEFAULT
    return lg if lg in i18n.LANGS else i18n.DEFAULT


def T(key, **kw):
    return i18n.t(key, lang(), **kw)


def R(codes):
    """Причины (список кодов или JSON-строка из БД) → текст на текущем языке."""
    if isinstance(codes, str):
        try:
            codes = json.loads(codes)
        except ValueError:
            return codes
    return i18n.reasons(codes or [], lang())


app.jinja_env.globals.update(t=T, R=R, lang=lang, DEMO=DEMO, dataset=lambda: DATASET, num=lambda x, nd=1: i18n.num(x, nd),
                             rc=lambda v: "h" if v >= config.RISK_BLOCK else ("m" if v >= config.RISK_ALLOW else "l"))


@app.route("/lang/<code>")
def set_lang(code):
    nxt = request.args.get("next", "/")
    if not nxt.startswith("/") or nxt.startswith("//"):
        nxt = "/"
    resp = redirect(nxt)
    if code in i18n.LANGS:
        resp.set_cookie("lang", code, max_age=3600 * 24 * 365, samesite="Strict", httponly=True,
                        secure=app.config["SESSION_COOKIE_SECURE"])
    return resp


from webapp.data_lab import bp as data_lab_bp  # noqa: E402
from webapp.pages import bp as pages_bp  # noqa: E402

app.register_blueprint(data_lab_bp)
app.register_blueprint(pages_bp)


# ------------------------------------------------------------------ БД
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB, detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close(_):
    if "db" in g:
        g.db.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, uid INTEGER, role TEXT, pw TEXT, totp TEXT,
                                 locked_until TEXT);
CREATE TABLE IF NOT EXISTS events(user_id INTEGER, ts TEXT, source TEXT, session_id INTEGER, action TEXT,
    resource TEXT, ip TEXT, device TEXT, success INTEGER, sum_click INTEGER, response_ms REAL, correct REAL,
    label INTEGER, attack_type TEXT);
CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, username TEXT, risk REAL,
    decision TEXT, reasons TEXT, ip TEXT, device TEXT, status TEXT DEFAULT 'open');
CREATE TABLE IF NOT EXISTS totp_used(username TEXT, ctr INTEGER, PRIMARY KEY(username, ctr));
"""


def demo_users():
    """Демо-учётки привязаны к пользователям обучающей выборки — у них есть базовый профиль."""
    hour_mu = BASE["hour_mu"] if BASE is not None else pd.Series(dtype=float)
    # пользователи с дневной активностью и достаточной историей
    day_users = [u for u, h in hour_mu.items() if 11 <= h <= 17][:4]
    day_users += [u for u in hour_mu.index if u not in day_users][:4 - len(day_users)]
    day_users = (day_users + [1, 2, 3, 4])[:4]
    ge = BASE["grade_edit_rate"] if BASE is not None else pd.Series(dtype=float)
    teacher = int(ge.idxmax()) if len(ge) else int(day_users[3])
    return [("student1", int(day_users[0]), "student"), ("student2", int(day_users[1]), "student"),
            ("student3", int(day_users[2]), "student"), ("teacher1", teacher, "teacher"),
            ("soc", 0, "admin")]


def remap_demo_users():
    """Новый набор данных → демо-учётки привязываются к его пользователям, журнал дня очищается."""
    con = sqlite3.connect(DB)
    for name, uid, _ in demo_users():
        con.execute("UPDATE users SET uid=?, locked_until=NULL WHERE username=?", (uid, name))
    con.execute("DELETE FROM events")
    con.commit()
    con.close()


@app.before_request
def _reload_model():
    if load_model():
        remap_demo_users()


def init_db(reset=False):
    if reset and DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    if not con.execute("SELECT 1 FROM users").fetchone():
        for name, uid, role in demo_users():
            con.execute("INSERT INTO users VALUES(?,?,?,?,?,NULL)",
                        (name, uid, role, passwords.hash_password("Demo#2026"), totp.random_secret()))
    con.commit()
    con.close()


# ------------------------------------------------------------------ безопасность HTTP
@app.after_request
def headers(resp):
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                               "img-src 'self' data:; font-src 'self'")
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if app.config["SESSION_COOKIE_SECURE"]:
        resp.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
    return resp


def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def check_csrf():
    if request.method == "POST" and not request.path.startswith("/api/"):
        if request.form.get("_csrf") != session.get("_csrf"):
            abort(400, "CSRF")


def login_required(role=None):
    def deco(fn):
        @wraps(fn)
        def wrap(*a, **k):
            if not session.get("user") or session.get("stage") != "ok":
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                abort(403)
            return fn(*a, **k)
        return wrap
    return deco


# ------------------------------------------------------------------ контекст и журнал
def context():
    """IP, устройство и время запроса. В демо-режиме их можно подменить для симуляции."""
    ip = request.remote_addr or "127.0.0.1"
    dev = "ua-" + hashlib.sha256(request.headers.get("User-Agent", "").encode()).hexdigest()[:10]
    now = datetime.now()
    if DEMO:
        ip = request.values.get("sim_ip") or session.get("sim_ip") or ip
        dev = request.values.get("sim_device") or session.get("sim_device") or dev
        h = request.values.get("sim_hour") or session.get("sim_hour")
        if h not in (None, ""):
            now = now.replace(hour=int(h) % 24)
    return ip, dev, now


def log_event(uid, action, *, ts=None, ip=None, device=None, success=1, resource="", response_ms=None, correct=None,
              sum_click=0, sid=None):
    ip0, dev0, now = context()
    ts = ts or (now if action in ("login", "login_fail") else _session_clock())
    db().execute("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,'none')",
                 (uid, ts.isoformat(sep=" "), "lms-prototype", session.get("sid", 0) if sid is None else sid, action,
                  resource, ip or ip0, device or dev0, success, sum_click, response_ms, correct))
    db().commit()


def _session_clock():
    """Время действия внутри сессии: реальное время, сдвинутое на смоделированный час входа."""
    base = session.get("t0")
    if not base:
        return context()[2]
    real0 = datetime.fromisoformat(session["real0"])
    # в демо-режиме API может «прокрутить» время сессии (симуляция пауз пользователя)
    return datetime.fromisoformat(base) + (datetime.now() - real0) + timedelta(seconds=session.get("sim_offset", 0))


def today_events(day):
    df = pd.read_sql("SELECT * FROM events WHERE substr(ts,1,10)=?", db(), params=(day.strftime("%Y-%m-%d"),))
    df["ts"] = pd.to_datetime(df.ts)
    return df[COLUMNS]


def score(uid, day):
    """Risk score пользователя по событиям текущих суток (UEBA) и коды причин."""
    if DET is None:
        return 0.0, ["r:no_model"]
    ev = today_events(day)
    # модель оценивает только те типы действий, которые были в её обучающем датасете
    # (OULAD — просмотры, EdNet/ASSISTments — ответы на задания); вход/выход учитываются всегда
    known = set((BUNDLE or {}).get("actions") or []) | {"login", "login_fail", "logout"}
    if len(known) > 3:
        unk = ~ev.action.isin(known)
        if unk.any() and "view_content" in known:
            # действие неизвестного модели типа считается обычным обращением к странице:
            # объём и темп действий оцениваются, а специфика (время ответа на тест) — нет
            ev = ev.copy()
            ev.loc[unk, "action"] = "view_content"
            ev.loc[unk, ["response_ms", "correct"]] = float("nan")
        else:
            ev = ev[~unk]
    # атрибуты ответа, которых не было в обучающем датасете, модели не передаются
    if BUNDLE and not BUNDLE.get("has_rt", True):
        ev = ev.assign(response_ms=float("nan"))
    if BUNDLE and not BUNDLE.get("has_correct", True):
        ev = ev.assign(correct=float("nan"))
    if ev.empty or uid not in set(ev.user_id):
        return 0.0, []
    f = extract(ev, BASE)
    X = to_matrix(f[f.user_id == uid])
    risk = float(DET.risk(X)[0])
    return risk, [f"f:{k}:{v:+.1f}" for k, v in DET.explain(X[0]) if abs(v) > 2]


def recent_fails(uid, now):
    t = (now - timedelta(minutes=15)).isoformat(sep=" ")
    return db().execute("SELECT COUNT(*) FROM events WHERE user_id=? AND action='login_fail' AND ts>=?",
                        (uid, t)).fetchone()[0]


def incident(username, risk, decision, reasons):
    ip, dev, now = context()
    db().execute("INSERT INTO incidents(ts,username,risk,decision,reasons,ip,device) VALUES(?,?,?,?,?,?,?)",
                 (now.isoformat(sep=" ", timespec="seconds"), username, round(risk, 1), decision,
                  json.dumps(list(reasons)), ip, dev))
    db().commit()


# ------------------------------------------------------------------ вход
def do_login(username, password):
    """Общая логика для формы и API. Возвращает (статус, risk, коды причин)."""
    ip, dev, now = context()
    u = db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if u is None:
        passwords.check_password(password, passwords.hash_password("x"))   # выравнивание времени ответа
        return "denied", 0.0, ["r:bad_login"]
    # блокировка всегда по реальным часам сервера (симулированный час входа на неё не влияет)
    if u["locked_until"] and datetime.fromisoformat(u["locked_until"]) > datetime.now():
        log_event(u["uid"], "login_fail", success=0)
        return "locked", 100.0, ["r:locked"]
    ok = passwords.check_password(password, u["pw"])
    sid = secrets.randbelow(10 ** 9)
    log_event(u["uid"], "login" if ok else "login_fail", success=int(ok), sid=sid)
    # у служебных учётных записей SOC нет поведенческого профиля в журнале LMS;
    # для них второй фактор обязателен всегда (см. policy.decide), UEBA не применяется
    risk, reasons = (0.0, []) if u["role"] == "admin" else score(u["uid"], now)
    d = decide(risk, role=u["role"], recent_fails=recent_fails(u["uid"], now), reasons=reasons)
    if d.action == BLOCK:
        db().execute("UPDATE users SET locked_until=? WHERE username=?",
                     ((datetime.now() + timedelta(minutes=15)).isoformat(sep=" ", timespec="seconds"), username))
        db().commit()
        incident(username, d.risk, "BLOCK", d.reasons)
        return "locked", d.risk, d.reasons
    if not ok:
        return "denied", d.risk, ["r:bad_login"]
    session.clear()
    session.update(user=username, uid=u["uid"], role=u["role"], risk=round(d.risk, 1), reasons=d.reasons,
                   sid=sid, sim_ip=ip if DEMO else None, sim_device=dev if DEMO else None,
                   t0=now.isoformat(), real0=datetime.now().isoformat(), incident_pending=d.incident)
    session.permanent = True
    if d.action == STEP_UP:
        session["stage"] = "mfa"
        return "mfa", d.risk, d.reasons
    session["stage"] = "ok"
    return "ok", d.risk, d.reasons


def do_mfa(code):
    u = db().execute("SELECT * FROM users WHERE username=?", (session["user"],)).fetchone()
    used = {r[0] for r in db().execute("SELECT ctr FROM totp_used WHERE username=?", (u["username"],))}
    before = set(used)
    ok = totp.verify(u["totp"], code, used=used)
    for c in used - before:
        db().execute("INSERT INTO totp_used VALUES(?,?)", (u["username"], c))
    if not ok:
        log_event(u["uid"], "login_fail", success=0, resource="totp")
        incident(u["username"], session.get("risk", 0), "MFA_FAIL", session.get("reasons", []) + ["r:totp_bad"])
        session.clear()
        db().commit()
        return False
    if session.pop("incident_pending", False):
        incident(u["username"], session.get("risk", 0), "STEP_UP_OK", session.get("reasons", []))
    session["stage"] = "ok"
    db().commit()
    return True


def continuous_check():
    """Непрерывная аутентификация: пересчёт риска после каждого действия в сессии."""
    risk, reasons = score(session["uid"], _session_clock())
    session["risk"] = round(risk, 1)
    if risk >= config.RISK_BLOCK and session.get("role") != "admin":
        incident(session["user"], risk, "SESSION_TERMINATED", reasons)
        session.clear()
        return False
    return True


# ------------------------------------------------------------------ страницы
@app.route("/", methods=["GET"])
def index():
    if session.get("stage") == "ok":
        return redirect(url_for("soc" if session.get("role") == "admin" else "course"))
    return redirect(url_for("login"))


def demo_contexts():
    """Варианты контекста для демонстрации: свой IP/устройство или чужие."""
    out = {"ips": [], "devices": []}
    if BASE is None:
        return out
    for name, uid, _ in demo_users()[:4]:
        for i in sorted(BASE["ips"].get(uid, []))[:1]:
            out["ips"].append((i, T("sim.home_ip", u=name, ip=i)))
        for d in sorted(BASE["devices"].get(uid, []))[:1]:
            out["devices"].append((d, T("sim.own_dev", u=name)))
    out["ips"] += [(ip, T("sim.foreign", ip=ip)) for ip in ("185.220.101.7", "91.132.4.20")]
    out["devices"] += [("unknown-new", T("sim.newdev")), ("python-requests/2.x", T("sim.bot"))]
    return out


def render_login(msg=None, code=200):
    accounts = []
    if DEMO:
        accounts = [{"u": r["username"], "role": r["role"]} for r in db().execute("SELECT username, role FROM users")]
    return render_template("login.html", msg=msg, ctx=demo_contexts(), accounts=accounts), code


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        status, _, _ = do_login(request.form.get("username", ""), request.form.get("password", ""))
        if status == "ok":
            return redirect(url_for("index"))
        if status == "mfa":
            return redirect(url_for("mfa"))
        return render_login(T("msg.locked") if status == "locked" else T("msg.bad"))
    return render_login()


@app.route("/mfa", methods=["GET", "POST"])
def mfa():
    if session.get("stage") != "mfa":
        return redirect(url_for("login"))
    if request.method == "POST":
        if do_mfa(request.form.get("code", "")):
            return redirect(url_for("index"))
        return render_login(T("msg.mfa_bad"))
    hint = None
    if DEMO:
        sec = db().execute("SELECT totp FROM users WHERE username=?", (session["user"],)).fetchone()[0]
        hint = totp.totp(sec)
    return render_template("mfa.html", risk=session.get("risk"), reasons=session.get("reasons", []), hint=hint)


MATERIALS = [  # (ресурс, қазақша, русский)
    ("site1", "1-дәріс. Курсқа кіріспе", "Лекция 1. Введение в курс"),
    ("site2", "2-дәріс. Қауіп модельдері", "Лекция 2. Модели угроз"),
    ("site3", "Практика: журналдарды талдау", "Практика: анализ журналов"),
    ("site4", "3-дәріс. Криптография", "Лекция 3. Криптография"),
    ("site5", "№1 зертханалық жұмыс", "Лабораторная работа №1"),
    ("site6", "4-дәріс. Аутентификация", "Лекция 4. Аутентификация"),
]
QUIZ = [  # (id, вопрос kk, вопрос ru, варианты, верный)
    ("q1", "NIST қай алгоритмді FIPS 203 ретінде стандарттады?", "Какой алгоритм стандартизован NIST как FIPS 203?",
     ["ML-KEM", "RSA", "AES", "SHA-1"], 0),
    ("q2", "UEBA қысқартпасы нені білдіреді?", "Что обозначает аббревиатура UEBA?",
     ["User and Entity Behavior Analytics", "Unified Endpoint Backup Agent", "User Encryption Based Authentication",
      "Universal Event Bus"], 0),
    ("q3", "Стандартты TOTP кодында неше сан бар?", "Сколько цифр в стандартном коде TOTP?", ["4", "6", "8", "12"], 1),
]


@app.route("/course")
@login_required()
def course():
    if session["role"] == "admin":
        return redirect(url_for("soc"))
    i = 0 if lang() == "kk" else 1
    mats = [(r, (kk, ru)[i]) for r, kk, ru in MATERIALS]
    quiz = [(q, (kk, ru)[i], opts, ok) for q, kk, ru, opts, ok in QUIZ]
    return render_template("course.html", materials=mats, quiz=quiz, risk=session.get("risk"),
                           qstart=datetime.now().timestamp())


@app.route("/action", methods=["POST"])
@login_required()
def action():
    a = request.form.get("action")
    if a not in ("view_content", "download", "grade_view", "grade_edit", "forum_post", "quiz_answer"):
        abort(400)
    if a == "grade_edit" and session["role"] not in ("teacher", "admin"):
        # попытка эскалации прав фиксируется как событие и сразу оценивается UEBA
        log_event(session["uid"], "grade_edit", resource=request.form.get("res", ""))
        incident(session["user"], session.get("risk", 0), "DENIED_PRIVILEGE", ["r:grade_student"])
        abort(403)
    kw = {}
    if a == "quiz_answer":
        q = next((q for q in QUIZ if q[0] == request.form.get("res")), None)
        if q:
            rt = (datetime.now().timestamp() - float(request.form.get("qstart", 0))) * 1000
            kw = {"response_ms": max(500.0, rt), "correct": float(int(request.form.get("answer", -1)) == q[4])}
    if a == "view_content":
        kw["sum_click"] = 1
    log_event(session["uid"], a, resource=request.form.get("res", ""), **kw)
    if not continuous_check():
        return render_login(T("msg.terminated"), 401)
    return redirect(url_for("course") + "#" + a)


@app.route("/logout", methods=["POST"])
def logout():
    if session.get("uid") is not None and session.get("stage") == "ok":
        log_event(session["uid"], "logout")
    session.clear()
    return redirect(url_for("login"))


@app.route("/soc")
@login_required("admin")
def soc():
    inc = db().execute("SELECT * FROM incidents ORDER BY id DESC LIMIT 50").fetchall()
    ev = db().execute("SELECT e.ts, u.username, e.action, e.ip, e.device FROM events e "
                      "LEFT JOIN users u ON u.uid=e.user_id ORDER BY e.rowid DESC LIMIT 25").fetchall()
    users, now = [], datetime.now()
    for r in db().execute("SELECT username, uid, role, locked_until FROM users WHERE role!='admin'"):
        risk, reasons = score(r["uid"], now)
        locked = r["locked_until"] and datetime.fromisoformat(r["locked_until"]) > now
        users.append({**dict(r), "risk": round(risk, 1), "reasons": reasons, "locked": locked})
    kpi = {"users": sum(1 for u in users if not u["locked"]), "inc": len(inc),
           "locked": sum(1 for u in users if u["locked"]),
           "avg": round(sum(u["risk"] for u in users) / max(1, len(users)))}
    return render_template("soc.html", incidents=inc, events=ev, users=users, kpi=kpi, model_ok=DET is not None,
                           ds=DATASET)


@app.route("/soc/chart/<name>")
@login_required("admin")
def chart(name):
    """Графики: сначала из папки активного набора данных, затем общие (PQC, большие данные)."""
    if not name.endswith(".png") or "/" in name:
        abort(404)
    d = MODEL.parent if MODEL is not None else None
    if d is not None and (d / name).exists():
        return send_from_directory(d, name)
    return send_from_directory(config.RESULTS_DIR, name)


@app.route("/soc/unlock/<username>", methods=["POST"])
@login_required("admin")
def unlock(username):
    db().execute("UPDATE users SET locked_until=NULL WHERE username=?", (username,))
    db().commit()
    return redirect(url_for("soc"))


# ------------------------------------------------------------------ API (для симуляции атак)
def _api_reasons(codes):
    lg = (request.get_json(silent=True) or {}).get("lang", "ru")
    return [i18n.reason(c, lg if lg in i18n.LANGS else "ru") for c in codes]


@app.route("/api/login", methods=["POST"])
def api_login():
    d = request.get_json(force=True)
    for k in ("sim_ip", "sim_device", "sim_hour"):
        if d.get(k) is not None:
            session[k] = d[k]
    status, risk, reasons = do_login(d.get("username", ""), d.get("password", ""))
    return jsonify(status=status, risk=round(risk, 1), reasons=_api_reasons(reasons)), \
        (200 if status in ("ok", "mfa") else 401)


@app.route("/api/mfa", methods=["POST"])
def api_mfa():
    if session.get("stage") != "mfa":
        return jsonify(status="no_mfa_pending"), 400
    ok = do_mfa(request.get_json(force=True).get("code", ""))
    return jsonify(status="ok" if ok else "mfa_failed"), (200 if ok else 401)


@app.route("/api/action", methods=["POST"])
def api_action():
    if session.get("stage") != "ok":
        return jsonify(status="unauthorized"), 401
    d = request.get_json(force=True)
    a = d.get("action")
    if DEMO and d.get("dt"):
        session["sim_offset"] = session.get("sim_offset", 0) + float(d["dt"])
    if a == "grade_edit" and session["role"] not in ("teacher", "admin"):
        log_event(session["uid"], "grade_edit")
        incident(session["user"], session.get("risk", 0), "DENIED_PRIVILEGE", ["r:grade_student"])
        return jsonify(status="forbidden"), 403
    log_event(session["uid"], a, resource=d.get("res", ""), response_ms=d.get("response_ms"), correct=d.get("correct"))
    if not continuous_check():
        return jsonify(status="session_terminated"), 401
    return jsonify(status="ok", risk=session.get("risk"))


# ------------------------------------------------------------------ HTTPS
def tls_context(cert_dir: Path):
    """TLS 1.3 с самоподписанным сертификатом (для стенда). В эксплуатации — nginx + PQ-TLS, см. deploy/."""
    import ssl
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    cert_dir.mkdir(exist_ok=True)
    crt, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    if not crt.exists():
        k = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
                          x509.NameAttribute(NameOID.ORGANIZATION_NAME, "LMS Secure (test bench)")])
        now = datetime.now(timezone.utc)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(days=1))
                .not_valid_after(now + timedelta(days=365))
                .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost"),
                               x509.IPAddress(__import__("ipaddress").ip_address("127.0.0.1"))]), critical=False)
                .sign(k, hashes.SHA256()))
        key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                        serialization.NoEncryption()))
        crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(crt, key)
    return ctx


init_db()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--https", action="store_true", help="запуск по HTTPS (TLS 1.3)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    args = ap.parse_args()
    ssl_ctx = None
    if args.https:
        app.config["SESSION_COOKIE_SECURE"] = True
        ssl_ctx = tls_context(ROOT / "webapp" / "certs")
    app.run(host="127.0.0.1", port=args.port, debug=False, ssl_context=ssl_ctx)
