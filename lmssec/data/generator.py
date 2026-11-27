"""Синтетический генератор журнала LMS в единой схеме + внедрение атак.

Поведение пользователей моделируется по характеристикам трёх датасетов:
  * OULAD       — просмотры ресурсов VLE с количеством кликов (sum_click);
  * EdNet       — поток ответов на вопросы с временем решения (elapsed_time);
  * ASSISTments — решение задач с правильностью и временем первого ответа.

Каждый пользователь получает «профиль» (привычные часы, домашние IP,
устройства, активность, уровень знаний), из которого генерируются сессии.
Атаки внедряются только в тестовый период (после TRAIN_DAYS), поэтому
базовые профили UEBA строятся на «чистых» данных — как при реальном
развёртывании системы.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .schema import COLUMNS

SOURCES = ["synthetic-oulad", "synthetic-ednet", "synthetic-assist"]

# Смесь действий в сессии для каждого типа источника
ACTION_MIX = {
    "synthetic-oulad":  {"view_content": 0.70, "download": 0.10, "forum_post": 0.08, "quiz_answer": 0.07, "grade_view": 0.05},
    "synthetic-ednet":  {"view_content": 0.20, "download": 0.03, "forum_post": 0.02, "quiz_answer": 0.70, "grade_view": 0.05},
    "synthetic-assist": {"view_content": 0.25, "download": 0.04, "forum_post": 0.03, "quiz_answer": 0.63, "grade_view": 0.05},
}


def _rand_ip(rng, subnets):
    s = subnets[rng.integers(len(subnets))]
    return f"{s}.{rng.integers(1, 255)}.{rng.integers(1, 255)}"


def _make_profiles(rng, n_users):
    profiles = []
    for uid in range(1, n_users + 1):
        role = "teacher" if rng.random() < 0.05 else "student"
        src = SOURCES[rng.integers(len(SOURCES))]
        night_owl = rng.random() < 0.08
        profiles.append({
            "user_id": uid,
            "role": role,
            "source": src,
            "hour_mu": rng.normal(22.5, 1.5) % 24 if night_owl else rng.normal(15, 2.5),
            "hour_sd": rng.uniform(1.0, 2.5),
            "home_ips": [_rand_ip(rng, config.HOME_SUBNETS) for _ in range(rng.integers(1, 3))],
            "devices": [f"dev-{uid}-{k}" for k in range(rng.integers(1, 3))],
            "p_active": rng.uniform(0.25, 0.85),
            "events_mu": rng.uniform(8, 35),
            "gap_mu": rng.uniform(40, 150),          # среднее время между действиями, с
            "ability": rng.beta(5, 3),               # вероятность верного ответа
            "rt_mu": rng.uniform(18_000, 60_000),    # среднее время ответа, мс
            "p_fail": rng.uniform(0.0, 0.08),        # вероятность ошибки ввода пароля
        })
    return profiles


class _Log:
    def __init__(self):
        self.rows = []
        self.sid = 0

    def new_session(self):
        self.sid += 1
        return self.sid

    def add(self, uid, ts, src, sid, action, resource="", ip="", device="", success=1,
            sum_click=0, response_ms=np.nan, correct=np.nan, label=0, attack="none"):
        self.rows.append((uid, ts, src, sid, action, resource, ip, device, success,
                          sum_click, response_ms, correct, label, attack))


def _normal_session(log, rng, p, day_start, *, label=0, attack="none", ip=None, device=None,
                    hour=None, extra_actions=None):
    uid, src = p["user_id"], p["source"]
    hour = (rng.normal(p["hour_mu"], p["hour_sd"]) % 24) if hour is None else hour
    t = day_start + pd.Timedelta(hours=float(hour))
    # естественная изменчивость: иногда другой IP (мобильный интернет, поездка)
    if ip is None:
        ip = p["home_ips"][rng.integers(len(p["home_ips"]))] if rng.random() > 0.06 \
            else _rand_ip(rng, config.HOME_SUBNETS)
    device = device or p["devices"][rng.integers(len(p["devices"]))]
    sid = log.new_session()
    while rng.random() < p["p_fail"]:
        log.add(uid, t, src, sid, "login_fail", ip=ip, device=device, success=0, label=label, attack=attack)
        t += pd.Timedelta(seconds=float(rng.uniform(4, 20)))
    log.add(uid, t, src, sid, "login", ip=ip, device=device, label=label, attack=attack)

    mix = dict(ACTION_MIX.get(src) or ACTION_MIX.get(f"synthetic-{src}", ACTION_MIX["synthetic-oulad"]))
    if p["role"] == "teacher":
        mix["grade_edit"] = 0.12
    acts, w = list(mix), np.array(list(mix.values()))
    w = w / w.sum()
    n = max(1, int(rng.poisson(p["events_mu"])))
    for a in rng.choice(acts, size=n, p=w):
        t += pd.Timedelta(seconds=float(rng.exponential(p["gap_mu"]) + 2))
        if a == "quiz_answer":
            log.add(uid, t, src, sid, a, resource=f"q{rng.integers(1, 3000)}", ip=ip, device=device,
                    response_ms=float(max(1500, rng.lognormal(np.log(p["rt_mu"]), 0.45))),
                    correct=float(rng.random() < p["ability"]), label=label, attack=attack)
        elif a == "view_content":
            log.add(uid, t, src, sid, a, resource=f"site{rng.integers(1, 800)}", ip=ip, device=device,
                    sum_click=int(rng.integers(1, 12)), label=label, attack=attack)
        else:
            log.add(uid, t, src, sid, a, resource=f"r{rng.integers(1, 500)}", ip=ip, device=device,
                    label=label, attack=attack)
    for a in (extra_actions or []):
        t += pd.Timedelta(seconds=float(rng.uniform(10, 60)))
        log.add(uid, t, src, sid, a, resource=f"grade{rng.integers(1, 200)}", ip=ip, device=device,
                label=1, attack="privilege_abuse")
    t += pd.Timedelta(seconds=float(rng.uniform(5, 60)))
    log.add(uid, t, src, sid, "logout", ip=ip, device=device, label=label, attack=attack)
    return t


# ---------------------------------------------------------------- атаки
def _attack_takeover(log, rng, p, day_start):
    uid, src = p["user_id"], p["source"]
    ip, dev = _rand_ip(rng, config.FOREIGN_SUBNETS), f"unknown-{rng.integers(1e6)}"
    t = day_start + pd.Timedelta(hours=float(rng.uniform(0, 24)))
    sid = log.new_session()
    for _ in range(rng.integers(0, 3)):
        log.add(uid, t, src, sid, "login_fail", ip=ip, device=dev, success=0, label=1, attack="account_takeover")
        t += pd.Timedelta(seconds=float(rng.uniform(2, 8)))
    log.add(uid, t, src, sid, "login", ip=ip, device=dev, label=1, attack="account_takeover")
    for _ in range(rng.integers(15, 60)):
        t += pd.Timedelta(seconds=float(rng.uniform(3, 25)))
        a = "download" if rng.random() < 0.7 else "grade_view"
        log.add(uid, t, src, sid, a, resource=f"r{rng.integers(1, 500)}", ip=ip, device=dev,
                label=1, attack="account_takeover")


def _attack_stuffing(log, rng, victims, day_start):
    ip = _rand_ip(rng, config.FOREIGN_SUBNETS)
    dev = "headless-bot"
    t = day_start + pd.Timedelta(hours=float(rng.uniform(1, 5)))
    for p in victims:
        sid = log.new_session()
        for _ in range(rng.integers(3, 12)):
            log.add(p["user_id"], t, p["source"], sid, "login_fail", ip=ip, device=dev, success=0,
                    label=1, attack="credential_stuffing")
            t += pd.Timedelta(seconds=float(rng.uniform(0.5, 3)))
        if rng.random() < 0.35:   # пароль подошёл
            log.add(p["user_id"], t, p["source"], sid, "login", ip=ip, device=dev, label=1,
                    attack="credential_stuffing")
            for _ in range(rng.integers(2, 8)):
                t += pd.Timedelta(seconds=float(rng.uniform(1, 5)))
                log.add(p["user_id"], t, p["source"], sid, "grade_view", ip=ip, device=dev, label=1,
                        attack="credential_stuffing")


def _attack_sharing(log, rng, p, day_start):
    h = rng.normal(p["hour_mu"], 1) % 24
    _normal_session(log, rng, p, day_start, hour=h)
    other_ip = _rand_ip(rng, [s for s in config.HOME_SUBNETS if not p["home_ips"][0].startswith(s)])
    for k in range(rng.integers(1, 3)):
        _normal_session(log, rng, p, day_start, label=1, attack="credential_sharing",
                        ip=other_ip, device=f"other-{rng.integers(1e6)}", hour=(h + rng.uniform(-0.3, 0.3)) % 24)


def _attack_scraping(log, rng, p, day_start):
    uid, src = p["user_id"], p["source"]
    ip = p["home_ips"][0] if rng.random() < 0.5 else _rand_ip(rng, config.FOREIGN_SUBNETS)
    dev = "python-requests/2.x"
    t = day_start + pd.Timedelta(hours=float(rng.uniform(0, 24)))
    sid = log.new_session()
    log.add(uid, t, src, sid, "login", ip=ip, device=dev, label=1, attack="bot_scraping")
    for _ in range(rng.integers(150, 500)):
        t += pd.Timedelta(seconds=float(rng.uniform(0.3, 2.5)))
        a = "view_content" if rng.random() < 0.6 else "download"
        log.add(uid, t, src, sid, a, resource=f"site{rng.integers(1, 800)}", ip=ip, device=dev,
                sum_click=1 if a == "view_content" else 0, label=1, attack="bot_scraping")


def _attack_cheating(log, rng, p, day_start):
    uid, src = p["user_id"], p["source"]
    ip, dev = p["home_ips"][0], p["devices"][0]
    t = day_start + pd.Timedelta(hours=float(rng.normal(p["hour_mu"], p["hour_sd"]) % 24))
    sid = log.new_session()
    log.add(uid, t, src, sid, "login", ip=ip, device=dev, label=1, attack="exam_cheating")
    for _ in range(rng.integers(20, 45)):
        t += pd.Timedelta(seconds=float(rng.uniform(2, 6)))
        log.add(uid, t, src, sid, "quiz_answer", resource=f"q{rng.integers(1, 3000)}", ip=ip, device=dev,
                response_ms=float(rng.uniform(1200, 4500)), correct=float(rng.random() < 0.97),
                label=1, attack="exam_cheating")


def _attack_privilege(log, rng, p, day_start):
    _normal_session(log, rng, p, day_start, label=1, attack="privilege_abuse",
                    extra_actions=["grade_edit"] * int(rng.integers(3, 10)))


ATTACK_FUNCS = {
    "account_takeover": _attack_takeover,
    "credential_sharing": _attack_sharing,
    "bot_scraping": _attack_scraping,
    "exam_cheating": _attack_cheating,
    "privilege_abuse": _attack_privilege,
}


def generate(n_users=config.N_USERS, n_days=config.N_DAYS, seed=config.SEED):
    """Возвращает (events: DataFrame, profiles: DataFrame)."""
    rng = np.random.default_rng(seed)
    profiles = _make_profiles(rng, n_users)
    start = pd.Timestamp(config.START_DATE)
    log = _Log()

    # Обычная активность
    for d in range(n_days):
        day = start + pd.Timedelta(days=d)
        weekend = day.dayofweek >= 5
        for p in profiles:
            if rng.random() < p["p_active"] * (0.6 if weekend else 1.0):
                _normal_session(log, rng, p, day)
                if rng.random() < 0.15:            # вторая сессия за день
                    _normal_session(log, rng, p, day)

    _inject(log, rng, profiles, start, config.TRAIN_DAYS, n_days)
    ev = pd.DataFrame(log.rows, columns=COLUMNS).sort_values(["ts", "user_id"]).reset_index(drop=True)
    prof = pd.DataFrame(profiles)[["user_id", "role", "source", "hour_mu", "p_active", "ability"]]
    return ev, prof


def _inject(log, rng, profiles, start, train_days, n_days):
    """Внедряет атаки в тестовый период [train_days, n_days)."""
    students = [p for p in profiles if p["role"] == "student"]
    n_att = max(5, int(len(profiles) * config.ATTACKED_USER_SHARE))
    attacked = rng.choice(len(students), size=min(n_att, len(students)), replace=False)
    types = list(ATTACK_FUNCS)
    for i, idx in enumerate(attacked):
        p = students[idx]
        atype = types[i % len(types)]
        for _ in range(rng.integers(1, 3)):
            d = int(rng.integers(train_days, n_days))
            ATTACK_FUNCS[atype](log, rng, p, start + pd.Timedelta(days=d))
    # Кампании credential stuffing: 3 волны по 10–20 жертв
    for _ in range(3):
        d = int(rng.integers(train_days, n_days))
        k = int(min(len(profiles), rng.integers(10, 21)))
        victims = [profiles[j] for j in rng.choice(len(profiles), size=k, replace=False)]
        _attack_stuffing(log, rng, victims, start + pd.Timedelta(days=d))


def inject_attacks(events: pd.DataFrame, seed=config.SEED, train_share=0.5):
    """Внедрение атак в журнал, полученный из реального датасета.

    Профили пользователей восстанавливаются по их фактическому поведению,
    поэтому атаки «вписываются» в реальные данные так же, как в синтетику.
    """
    rng = np.random.default_rng(seed)
    ev = events.copy()
    ev["day"] = ev["ts"].dt.normalize()
    start = ev["day"].min()
    n_days = int((ev["day"].max() - start).days) + 1
    if n_days < 4:
        raise ValueError("Для разделения на обучение и тест журнал должен охватывать хотя бы 4 дня")
    train_days = max(1, int(n_days * train_share))

    profiles = []
    for uid, g in ev.groupby("user_id"):
        q = g[g.action == "quiz_answer"]
        h = g.ts.dt.hour + g.ts.dt.minute / 60
        profiles.append({
            "user_id": uid, "role": "student", "source": g.source.iloc[0],
            "hour_mu": float(h.mean()), "hour_sd": float(max(h.std() if len(h) > 1 else 1.5, 0.8)),
            "home_ips": list(g.ip.value_counts().index[:2]), "devices": list(g.device.value_counts().index[:2]),
            "p_active": 0.5, "events_mu": float(max(5, g.groupby("session_id").size().mean())),
            "gap_mu": 60.0, "ability": float(q.correct.mean()) if len(q) else 0.6,
            "rt_mu": float(q.response_ms.median()) if len(q) else 30_000.0, "p_fail": 0.03,
        })
    log = _Log()
    log.sid = int(ev.session_id.max()) + 1
    _inject(log, rng, profiles, start, train_days, n_days)
    att = pd.DataFrame(log.rows, columns=COLUMNS)
    out = pd.concat([events, att], ignore_index=True).sort_values(["ts", "user_id"]).reset_index(drop=True)
    return out, start + pd.Timedelta(days=train_days)


if __name__ == "__main__":
    ev, prof = generate()
    print(ev.shape)
    print(ev.attack_type.value_counts())
