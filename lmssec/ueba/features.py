"""Извлечение поведенческих признаков UEBA.

Единица анализа — «сущность × окно»: пользователь за сутки (user-day).
Признаки трёх групп:
  1. Абсолютные (объём и состав действий, ошибки входа, скорость действий).
  2. Отклонение от личного базового профиля (baseline), построенного
     на обучающем периоде: необычный час, новый IP/устройство, всплеск
     объёма, аномальная скорость и точность ответов.
  3. Признаки связанных сущностей (IP-адрес): сколько разных учётных
     записей и неудачных входов прошло через тот же IP за сутки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

FEATURES = [
    "n_events", "n_sessions", "n_fail", "fail_ratio", "n_ip", "n_device",
    "new_ip_share", "new_device", "geo_foreign_share", "hour_dev", "night_share",
    "n_download", "n_grade_view", "grade_edit_excess", "n_quiz", "max_epm", "median_gap_s",
    "rt_z", "acc_dev", "fast_correct_share", "concurrent_sessions", "ip_user_fanout",
    "ip_fail_fanout", "volume_z",
]

SHRINK_K = 5          # «псевдо-наблюдений» нормы при сжатии признаков ответов

LOG_FEATURES = ["n_events", "n_sessions", "n_fail", "n_download", "n_grade_view", "n_quiz",
                "max_epm", "median_gap_s", "ip_user_fanout", "ip_fail_fanout", "grade_edit_excess"]


def _circ_dist(a, b):
    d = np.abs(a - b) % 24
    return np.minimum(d, 24 - d)


def build_baselines(ev_train: pd.DataFrame) -> dict:
    """Личные профили поведения пользователей по обучающему периоду."""
    e = ev_train.copy()
    e["day"] = e.ts.dt.normalize()
    logins = e[e.action == "login"]
    h = logins.ts.dt.hour + logins.ts.dt.minute / 60
    # круговое среднее часа входа
    ang = h / 24 * 2 * np.pi
    s = pd.DataFrame({"u": logins.user_id, "sin": np.sin(ang), "cos": np.cos(ang), "h": h})
    g = s.groupby("u")
    hour_mu = (np.arctan2(g.sin.mean(), g.cos.mean()) / (2 * np.pi) * 24) % 24
    hour_sd = s.assign(d=_circ_dist(s.h, s.u.map(hour_mu))).groupby("u").d.mean().clip(lower=1.0)

    daily = e.groupby(["user_id", "day"]).size()
    vol = daily.groupby("user_id").agg(["mean", "std"]).fillna(1.0)

    q = e[e.action == "quiz_answer"].dropna(subset=["response_ms"])
    rt = np.log(q.response_ms.clip(lower=100)).groupby(q.user_id).agg(["mean", "std"])
    acc = q.groupby("user_id").correct.mean()
    ge = (e[e.action == "grade_edit"].groupby("user_id").size() / e.groupby("user_id").day.nunique()).fillna(0)
    ge = ge[ge > 0]

    return {
        "hour_mu": hour_mu, "hour_sd": hour_sd,
        "vol_mu": vol["mean"], "vol_sd": vol["std"].clip(lower=3.0),
        "rt_mu": rt["mean"], "rt_sd": rt["std"].fillna(0.5).clip(lower=0.3),
        "acc": acc, "grade_edit_rate": ge,
        "ips": e.groupby("user_id").ip.agg(set), "devices": e.groupby("user_id").device.agg(set),
        "global": {"hour_mu": float(hour_mu.median()) if len(hour_mu) else 15.0,
                   "rt_mu": float(rt["mean"].median()) if len(rt) else np.log(30000),
                   "acc": float(acc.median()) if len(acc) else 0.6,
                   "gap": float(e.sort_values("ts").groupby(["user_id", "session_id"]).ts.diff()
                                .dt.total_seconds().median() or 60.0)},
    }


def extract(events: pd.DataFrame, base: dict) -> pd.DataFrame:
    """Возвращает таблицу user-day с признаками и метками (label, attack_type)."""
    e = events.copy()
    e["day"] = e.ts.dt.normalize()
    key = ["user_id", "day"]
    G = base["global"]
    is_ = lambda a: (e.action == a).astype(int)
    e["is_fail"], e["is_login"] = is_("login_fail"), is_("login")
    e["is_dl"], e["is_gv"], e["is_ge"], e["is_q"] = is_("download"), is_("grade_view"), is_("grade_edit"), is_("quiz_answer")
    e["hour"] = e.ts.dt.hour + e.ts.dt.minute / 60
    e["night"] = (e.hour < 6).astype(int)
    e["foreign"] = e.ip.str.startswith(tuple(config.FOREIGN_SUBNETS)).astype(int)  # аналог GeoIP: страна ≠ KZ
    known_ips, known_dev = base["ips"], base["devices"]
    e["new_ip"] = [int(ip not in known_ips.get(u, ())) for u, ip in zip(e.user_id, e.ip)]
    e["new_dev"] = [int(d not in known_dev.get(u, ())) for u, d in zip(e.user_id, e.device)]
    e["gap"] = e.sort_values("ts").groupby(["user_id", "session_id"]).ts.diff().dt.total_seconds()
    e["minute"] = e.ts.dt.floor("min")

    g = e.groupby(key)
    f = pd.DataFrame({
        "n_events": g.size(),
        "n_sessions": g.session_id.nunique(),
        "n_fail": g.is_fail.sum(),
        "n_login": g.is_login.sum(),
        "n_ip": g.ip.nunique(),
        "n_device": g.device.nunique(),
        "new_ip_share": g.new_ip.mean(),
        "new_device": g.new_dev.max(),
        "geo_foreign_share": g.foreign.mean(),
        "night_share": g.night.mean(),
        "n_download": g.is_dl.sum(),
        "n_grade_view": g.is_gv.sum(),
        "n_grade_edit": g.is_ge.sum(),
        "n_quiz": g.is_q.sum(),
        "median_gap_s": g.gap.median(),
        "label": g.label.max(),
    })
    f["fail_ratio"] = f.n_fail / (f.n_fail + f.n_login).clip(lower=1)
    f["max_epm"] = e.groupby(key + ["minute"]).size().groupby(level=[0, 1]).max()
    at = e[e.label == 1].groupby(key).attack_type.agg(lambda s: s.mode().iloc[0])
    f["attack_type"] = at.reindex(f.index).fillna("none")

    # отклонение часа входа от личной нормы (в единицах личного разброса)
    lg = e[e.action.isin(["login", "login_fail"])]
    mu = lg.user_id.map(base["hour_mu"]).fillna(G["hour_mu"])
    sd = lg.user_id.map(base["hour_sd"]).fillna(3.0)
    f["hour_dev"] = (_circ_dist(lg.hour, mu) / sd).groupby([lg.user_id, lg.day]).max().reindex(f.index).fillna(0)

    # всплеск объёма активности
    u = f.index.get_level_values(0)
    f["volume_z"] = (f.n_events.values - u.map(base["vol_mu"]).fillna(20).values) / u.map(base["vol_sd"]).fillna(10).values

    # скорость и точность ответов относительно личной нормы
    q = e[(e.action == "quiz_answer") & e.response_ms.notna()].copy()
    q["lrt"] = np.log(q.response_ms.clip(lower=100))
    q["rt_z"] = (q.lrt - q.user_id.map(base["rt_mu"]).fillna(G["rt_mu"])) / q.user_id.map(base["rt_sd"]).fillna(0.5)
    q["fast_ok"] = ((q.rt_z < -2) & (q.correct == 1)).astype(int)
    qg = q.groupby(["user_id", "day"])
    # сжатие к норме по числу ответов (эмпирический Байес): по 1–2 ответам точность и скорость
    # почти ничего не говорят (0 % или 100 %), по 25 ответам — говорят много
    nq = qg.size()
    w = nq / (nq + SHRINK_K)
    f["rt_z"] = (qg.rt_z.median() * w).reindex(f.index).fillna(0)
    acc = qg.correct.mean()
    nc = qg.correct.count()
    wc = nc / (nc + SHRINK_K)
    f["acc_dev"] = ((acc - acc.index.get_level_values(0).map(base["acc"]).fillna(G["acc"]).values) * wc
                    ).reindex(f.index).fillna(0)
    f["fast_correct_share"] = (qg.fast_ok.mean() * w).reindex(f.index).fillna(0)

    # необычное изменение оценок с учётом роли (у преподавателя это норма)
    f["grade_edit_excess"] = (f.n_grade_edit - u.map(base["grade_edit_rate"]).fillna(0).values * 3).clip(lower=0)

    # одновременные сессии с разных IP (передача учётной записи)
    s = e.groupby(["user_id", "day", "session_id"]).agg(start=("ts", "min"), end=("ts", "max"), ip=("ip", "first")).reset_index()
    s = s.sort_values(["user_id", "start"])
    s["prev_end"] = s.groupby("user_id").end.shift()
    s["prev_ip"] = s.groupby("user_id").ip.shift()
    s["conc"] = ((s.start < s.prev_end) & (s.ip != s.prev_ip)).astype(int)
    f["concurrent_sessions"] = s.groupby(["user_id", "day"]).conc.sum().reindex(f.index).fillna(0)

    # сущность «IP»: сколько учётных записей и неудачных входов через тот же адрес
    ipd = e.groupby(["day", "ip"]).agg(users=("user_id", "nunique"), fails=("is_fail", "sum")).reset_index()
    ue = e[["user_id", "day", "ip"]].drop_duplicates().merge(ipd, on=["day", "ip"])
    agg = ue.groupby(["user_id", "day"]).agg(ip_user_fanout=("users", "max"), ip_fail_fanout=("fails", "max"))
    f = f.join(agg)
    f["median_gap_s"] = f.median_gap_s.fillna(G.get("gap", 60.0))
    return f.reset_index()


def to_matrix(f: pd.DataFrame) -> np.ndarray:
    X = f[FEATURES].astype(float).copy()
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c].clip(lower=0))
    X["volume_z"] = np.sign(X.volume_z) * np.log1p(np.abs(X.volume_z))
    return X.fillna(0).values
