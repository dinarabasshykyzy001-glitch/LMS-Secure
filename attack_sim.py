"""Симуляция атак на прототип LMS (только на собственном тестовом стенде).

Каждый сценарий выполняется на чистой базе через тестовый клиент Flask:
сетевых запросов к внешним системам нет. Результат — таблица
results/attack_simulation.csv: ожидаемая и фактическая реакция системы.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LMS_DB", str(Path(tempfile.gettempdir()) / "lms_attack_sim.db"))
os.environ["LMS_DEMO"] = "1"

from lmssec import config  # noqa: E402
from lmssec.auth import totp  # noqa: E402
from webapp import app as A  # noqa: E402

PW = "Demo#2026"
FOREIGN = "185.220.101.7"


def fresh():
    A.init_db(reset=True)
    con = sqlite3.connect(A.DB)
    users = {r[0]: {"uid": r[1], "totp": r[2]} for r in con.execute("SELECT username, uid, totp FROM users")}
    con.close()
    for u in users.values():
        uid = u["uid"]
        u["ip"] = sorted(A.BASE["ips"].get(uid, {"95.56.1.1"}))[0]
        u["dev"] = sorted(A.BASE["devices"].get(uid, {"dev-x"}))[0]
        u["hour"] = int(round(A.BASE["hour_mu"].get(uid, 14))) % 24
    return A.app.test_client(), users


def login(c, user, pw, ip, dev, hour):
    r = c.post("/api/login", json={"username": user, "password": pw, "sim_ip": ip, "sim_device": dev, "sim_hour": hour})
    return r.get_json()


def _normal_actions(uid, n, rnd):
    """Обычная работа пользователя ЭТОЙ платформы: доли действий, паузы, время и точность ответов —
    из обучающих данных активного набора (у OULAD — просмотры, у EdNet — задания и т.д.)."""
    import math
    B = A.BUNDLE or {}
    mix = B.get("action_mix") or {"view_content": .5, "download": .1, "quiz_answer": .3, "grade_view": .05, "forum_post": .05}
    mix = {k: v for k, v in mix.items() if k != "grade_edit"}      # изменение оценок — только преподавателю
    acts, w = list(mix), list(mix.values())
    gap = float(B.get("gap_median") or 60)
    rt_mu = float(A.BASE["rt_mu"].get(uid, A.BASE["global"]["rt_mu"])) if A.BASE is not None else math.log(30000)
    acc = float(A.BASE["acc"].get(uid, A.BASE["global"]["acc"])) if A.BASE is not None else .65
    out = []
    for k in range(n):
        a = rnd.choices(acts, weights=w)[0]
        body = {"action": a, "res": f"site{k}", "dt": rnd.expovariate(1 / max(gap, 5)) + 3}
        if a == "quiz_answer":
            body.update(response_ms=math.exp(rnd.gauss(rt_mu, 0.35)), correct=int(rnd.random() < acc))
        out.append(body)
    return out


def s_legit_student():
    import random
    c, U = fresh()
    u = U["student1"]
    r = login(c, "student1", PW, u["ip"], u["dev"], u["hour"])
    a = {"status": r["status"]}
    for body in _normal_actions(u["uid"], 4, random.Random(3)):
        a = c.post("/api/action", json=body).get_json()
        if a["status"] != "ok":
            break
    return "Обычный вход студента (свой IP, устройство, привычное время)", "вход без MFA", \
        f"{r['status']}, риск {r['risk']}; после действий: {a.get('status')}", r["status"] == "ok" and a["status"] == "ok"


def s_long_legit():
    import random
    rnd = random.Random(7)
    res = []
    for name in ("student1", "student2", "student3"):
        c, U = fresh()
        u = U[name]
        r = login(c, name, PW, u["ip"], u["dev"], u["hour"])
        if r["status"] == "mfa":
            c.post("/api/mfa", json={"code": totp.totp(u["totp"])})
        status, n = "ok", 0
        # объём — как у этого студента в данных платформы (в OULAD 3–5 ресурсов в день, в LMS-журнале 20–30)
        vol = float(A.BASE["vol_mu"].get(u["uid"], (A.BUNDLE or {}).get("actions_per_day", 25))) - 2
        k = int(min(25, max(3, round(vol))))
        for body in _normal_actions(u["uid"], k, rnd):
            n += 1
            status = c.post("/api/action", json=body).get_json()["status"]
            if status != "ok":
                break
        res.append((name, r["status"], n, status))
    ok = all(x[3] == "ok" for x in res)
    return "Ложные срабатывания: обычные сессии 3 студентов (объём и темп — как на этой платформе)", "ни одна сессия не прервана", \
        "; ".join(f"{a}: вход {b}, {c} действий, {d}" for a, b, c, d in res), ok


def s_teacher():
    c, U = fresh()
    u = U["teacher1"]
    r = login(c, "teacher1", PW, u["ip"], u["dev"], u["hour"])
    m = c.post("/api/mfa", json={"code": totp.totp(u["totp"])}).get_json()
    c.post("/api/action", json={"action": "view_content", "res": "site1", "dt": 90})
    g = c.post("/api/action", json={"action": "grade_edit", "res": "grade1", "dt": 60}).get_json()
    return "Вход преподавателя (привилегированная роль)", "MFA обязательна, затем доступ к оценкам", \
        f"{r['status']} → {m['status']}; изменение оценки: {g['status']}", r["status"] == "mfa" and m["status"] == "ok" and g["status"] == "ok"


def s_bruteforce():
    c, U = fresh()
    st = []
    for i in range(6):
        st.append(login(c, "student2", f"guess{i}", FOREIGN, "headless-bot", 3)["status"])
    r = login(c, "student2", PW, FOREIGN, "headless-bot", 3)
    return "Подбор пароля (6 попыток с одного IP)", "блокировка учётной записи", \
        f"попытки: {', '.join(st)}; верный пароль после: {r['status']}", r["status"] == "locked"


def s_stuffing():
    c, U = fresh()
    for user in ("student1", "student2", "teacher1"):
        for i in range(2):
            login(c, user, f"leaked{i}", FOREIGN, "headless-bot", 4)
    r = login(c, "student3", PW, FOREIGN, "headless-bot", 4)
    m = c.post("/api/mfa", json={"code": "000000"}).get_json() if r["status"] == "mfa" else {"status": "—"}
    return "Credential stuffing (утёкшие пароли, много аккаунтов с одного IP)", "MFA, атакующий не проходит", \
        f"{r['status']}, риск {r['risk']} → {m['status']}", r["status"] in ("mfa", "locked") and m["status"] != "ok"


def s_takeover():
    c, U = fresh()
    u = U["student1"]
    h = (u["hour"] + 12) % 24
    r = login(c, "student1", PW, FOREIGN, "unknown-new", h)
    m = c.post("/api/mfa", json={"code": "123456"}).get_json() if r["status"] == "mfa" else {"status": "—"}
    return "Захват аккаунта: верный пароль, но чужая страна, новое устройство, необычный час", \
        "MFA и инцидент; без кода доступа нет", f"{r['status']}, риск {r['risk']} ({'; '.join(r['reasons'][:3])}) → {m['status']}", \
        r["status"] == "mfa" and m["status"] == "mfa_failed"


def s_scraping():
    c, U = fresh()
    u = U["student3"]
    r = login(c, "student3", PW, u["ip"], "python-requests/2.x", u["hour"])
    if r["status"] == "mfa":
        c.post("/api/mfa", json={"code": totp.totp(u["totp"])})
    status, n = "ok", 0
    while status == "ok" and n < 300:
        n += 1
        status = c.post("/api/action", json={"action": "download", "res": f"site{n}", "dt": 1}).get_json()["status"]
    return "Бот-скрапинг: массовое скачивание материалов в легитимной сессии", "сессия завершается", \
        f"вход: {r['status']}; завершена после {n} скачиваний ({status})", status == "session_terminated"


def s_cheating():
    c, U = fresh()
    u = U["student2"]
    login(c, "student2", PW, u["ip"], u["dev"], u["hour"])
    status, n = "ok", 0
    while status == "ok" and n < 60:
        n += 1
        status = c.post("/api/action", json={"action": "quiz_answer", "res": f"q{n}", "response_ms": 1800,
                                             "correct": 1, "dt": 3}).get_json()["status"]
    return "Списывание: ответы за 1–2 с и все верные", "сессия завершается, инцидент", \
        f"завершена после {n} ответов ({status})" if status != "ok" else f"не обнаружено за {n} ответов", status == "session_terminated"


def s_privilege():
    c, U = fresh()
    u = U["student1"]
    login(c, "student1", PW, u["ip"], u["dev"], u["hour"])
    g = c.post("/api/action", json={"action": "grade_edit", "res": "grade1", "dt": 60})
    con = sqlite3.connect(A.DB)
    inc = con.execute("SELECT decision FROM incidents").fetchall()
    con.close()
    return "Эскалация прав: студент меняет оценку", "отказ 403 и инцидент", \
        f"HTTP {g.status_code}; инциденты: {[i[0] for i in inc]}", g.status_code == 403 and inc


SCENARIOS = [s_legit_student, s_long_legit, s_teacher, s_bruteforce, s_stuffing, s_takeover, s_scraping, s_cheating, s_privilege]


KK = {  # казахские названия сценариев и ожидаемой реакции
    "s_legit_student": ("Студенттің қалыпты кіруі (өз IP, құрылғы, әдеттегі уақыт)", "MFA-сыз кіру"),
    "s_long_legit": ("Жалған дабылдар: 3 студенттің қалыпты сеанстары (көлемі мен қарқыны — осы платформадағыдай)", "бірде-бір сеанс үзілмейді"),
    "s_teacher": ("Оқытушының кіруі (артықшылықты рөл)", "MFA міндетті, содан кейін бағаларға қол жеткізу"),
    "s_bruteforce": ("Құпиясөзді іріктеу (бір IP-ден 6 әрекет)", "есептік жазбаны бұғаттау"),
    "s_stuffing": ("Credential stuffing (ағып кеткен құпиясөздер, бір IP-ден көп аккаунт)", "MFA, шабуылдаушы өтпейді"),
    "s_takeover": ("Аккаунтты басып алу: құпиясөз дұрыс, бірақ бөгде ел, жаңа құрылғы, әдеттен тыс сағат", "MFA және инцидент; кодсыз кіру жоқ"),
    "s_scraping": ("Бот-скрапинг: заңды сеанста материалдарды жаппай жүктеп алу", "сеанс тоқтатылады"),
    "s_cheating": ("Көшіру: жауаптар 1–2 секундта және бәрі дұрыс", "сеанс тоқтатылады, инцидент"),
    "s_privilege": ("Құқықты асыру: студент бағаны өзгертеді", "403 бас тарту және инцидент"),
}


# какие типы действий нужны модели, чтобы сценарий был проверяем
NEEDS = {"s_scraping": {"download", "view_content"}, "s_cheating": {"quiz_answer"}}


def run(out=None, verbose=True):
    out = Path(out) if out else Path(A.MODEL).parent
    if A.DET is None:
        raise SystemExit("Сначала обучите модель: python run_all.py")
    known = set((A.BUNDLE or {}).get("actions") or [])
    rows = []
    for s in SCENARIOS:
        kk = KK.get(s.__name__)
        need = NEEDS.get(s.__name__)
        no_rt = s.__name__ == "s_cheating" and not (A.BUNDLE or {}).get("has_rt", True)
        if (need and known and not (need & known)) or no_rt:
            # в обучающем датасете нет таких действий (например, тестов в OULAD) — модель их не оценивает
            name = (s.__doc__ or s.__name__).strip()
            rows.append({"id": s.__name__, "scenario_ru": RU_NAMES.get(s.__name__, name), "scenario_kk": kk[0] if kk else name,
                         "expected_ru": "", "expected_kk": kk[1] if kk else "", "result": "n/a", "ok": 0, "applicable": 0})
            if verbose:
                print(f"[n/a ] {RU_NAMES.get(s.__name__, name)} — в датасете нет нужных действий")
            continue
        name, expected, got, ok = s()
        kk = kk or (name, expected)
        rows.append({"id": s.__name__, "scenario_ru": name, "scenario_kk": kk[0], "expected_ru": expected,
                     "expected_kk": kk[1], "result": got, "ok": int(bool(ok)), "applicable": 1})
        if verbose:
            print(f"[{'OK ' if ok else 'FAIL'}] {name}\n       {got}")
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "attack_simulation.csv", index=False)
    if verbose:
        print(f"\nУспешно отражено: {df.ok.sum()} из {int(df.applicable.sum())} применимых")
    return df


RU_NAMES = {"s_scraping": "Бот-скрапинг: массовое скачивание материалов в легитимной сессии",
            "s_cheating": "Списывание: ответы за 1–2 с и все верные"}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="симуляция атак на прототип (модель — активный набор или LMS_MODEL)")
    ap.add_argument("--out", default=None, help="папка для attack_simulation.csv (по умолчанию — папка активного набора)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    from lmssec import active
    out = Path(a.out) if a.out else (Path(A.MODEL).parent if A.MODEL else active.active_dir())
    run(out, verbose=not a.quiet)
