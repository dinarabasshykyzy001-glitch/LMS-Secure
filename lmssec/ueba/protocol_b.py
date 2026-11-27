"""Протокол В: отдельная калибровочная часть, базовые правила, доверительные интервалы,
несколько начальных значений и проверка случайного леса без утечки (таблица 7а статьи).

Протокол А (основной конвейер pipeline.py): модели обучаются на всём обучающем периоде,
порог — 99,7-й перцентиль оценок на тех же обучающих данных.

Протокол В: модели обучаются на первых 80 % обучающего периода, а последние 20 %
(без атак) — калибровочная часть; порог = 99,7-й перцентиль оценок полных user-day
калибровочной части. Тестовый период не меняется.

Доверительные интервалы — кластерный бутстрэп по пользователям (1000 повторов, 95 %):
наблюдения одного пользователя зависимы, поэтому повторно выбираются пользователи целиком.

Базовые правила без обучения:
  E1 — (новый IP или новое устройство) и ночная активность (00:00–06:00), или ≥ 5 неудачных входов за сутки;
  E2 — новый IP или новое устройство, или ≥ 5 неудачных входов за сутки.

Случайный лес с учителем (верхний ориентир) оценивается на тестовом периоде двумя способами:
GroupKFold по пользователям (5 частей) и по времени (обучение на первой половине тестового
периода, проверка на второй).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from .. import config
from .features import build_baselines, extract, to_matrix
from .models import UEBADetector
from .pipeline import prefix_snapshots

CALIB_SHARE = 0.2
N_BOOT = 1000


# ------------------------------------------------------------------ обучение
def fit_detector(ev_fit, seed):
    base = build_baselines(ev_fit)
    f = extract(ev_fit, base)
    f = pd.concat([f, extract(prefix_snapshots(ev_fit, seed=seed), base)], ignore_index=True)
    det = UEBADetector(seed=seed).fit(to_matrix(f[f.label == 0]))
    return det, base


def protocol_a(events, train_end, seed):
    det, base = fit_detector(events[events.ts < train_end], seed)
    f_test = extract(events[events.ts >= train_end], base)
    s = det.score(to_matrix(f_test))
    pred = {m: (s[m] > det.thresholds[m]).astype(int) for m in ("Ensemble", "LOF")}
    return f_test, pred, det, base


def protocol_b(events, train_end, seed, calib_share=CALIB_SHARE):
    start = events.ts.min().normalize()
    train_days = (pd.Timestamp(train_end) - start).days
    cal_start = start + pd.Timedelta(days=int(round(train_days * (1 - calib_share))))
    det, base = fit_detector(events[events.ts < cal_start], seed)
    f_cal = extract(events[(events.ts >= cal_start) & (events.ts < train_end)], base)
    f_cal = f_cal[f_cal.label == 0]
    s_cal = det.score(to_matrix(f_cal))
    thr = {m: np.percentile(s_cal[m], config.THRESHOLD_PERCENTILE) for m in ("Ensemble", "LOF")}
    f_test = extract(events[events.ts >= train_end], base)
    s = det.score(to_matrix(f_test))
    pred = {m: (s[m] > thr[m]).astype(int) for m in ("Ensemble", "LOF")}
    return f_test, pred, det, base, thr, cal_start


# ------------------------------------------------------------------ правила
def rules(f):
    new = (f.new_ip_share > 0) | (f.new_device > 0)
    fails = f.n_fail >= 5
    return {"E1": ((new & (f.night_share > 0)) | fails).astype(int).values,
            "E2": (new | fails).astype(int).values}


# ------------------------------------------------------------------ случайный лес
def _rf(seed):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)


def rf_groupkfold(f_test, seed):
    X, y, g = to_matrix(f_test), f_test.label.values, f_test.user_id.values
    pred = np.zeros(len(y), int)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        pred[te] = _rf(seed).fit(X[tr], y[tr]).predict(X[te])
    return y, pred


def rf_time(f_test, seed):
    days = np.sort(f_test.day.unique())
    mid = days[len(days) // 2]
    tr, te = f_test.day < mid, f_test.day >= mid
    X, y = to_matrix(f_test), f_test.label.values
    if y[tr].sum() == 0 or y[te].sum() == 0:
        return y[te], np.zeros(te.sum(), int)
    return y[te], _rf(seed).fit(X[tr], y[tr]).predict(X[te])


# ------------------------------------------------------------------ метрики и бутстрэп
def point(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); fpr = fp / max(fp + tn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"recall": rec, "fpr": fpr, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def cluster_bootstrap(users, y, p, n_boot=N_BOOT, seed=config.SEED):
    """95 % ДИ recall, FPR, F1 при повторной выборке пользователей целиком."""
    df = pd.DataFrame({"u": users, "tp": (p == 1) & (y == 1), "fn": (p == 0) & (y == 1),
                       "fp": (p == 1) & (y == 0), "tn": (p == 0) & (y == 0)}).groupby("u").sum()
    C = df[["tp", "fn", "fp", "tn"]].values.astype(float)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(C), np.full(len(C), 1 / len(C)), size=n_boot)   # сколько раз взят каждый пользователь
    tp, fn, fp, tn = (W @ C).T
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = tp / (tp + fn); fpr = fp / (fp + tn); f1 = 2 * tp / (2 * tp + fp + fn)
    q = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5]))
    return {"recall": q(rec), "fpr": q(fpr), "f1": q(f1)}


# ------------------------------------------------------------------ оценка после каждого действия
def per_action(events, train_end, det, base, n_points=10):
    """Риск при входе и после 10 %, 20 %, …, 100 % событий каждого нормального тестового user-day."""
    e = events[events.ts >= train_end].sort_values("ts").copy()
    e["day"] = e.ts.dt.normalize()
    lab = e.groupby(["user_id", "day"]).label.transform("max")
    e = e[lab == 0]
    pos = e.groupby(["user_id", "day"]).cumcount()
    size = e.groupby(["user_id", "day"]).ts.transform("size")
    risks = []
    # вход: только первое событие суток (login)
    for k in range(n_points + 1):
        keep = pos <= (0 if k == 0 else np.ceil(k / n_points * size) - 1)
        f = extract(e[keep].drop(columns="day"), base)
        risks.append(pd.Series(det.risk(to_matrix(f)), index=pd.MultiIndex.from_frame(f[["user_id", "day"]])))
    R = pd.concat(risks, axis=1)
    login = R.iloc[:, 0]
    return {"days": len(R),
            "totp_at_login": float(((login >= config.RISK_ALLOW) & (login < config.RISK_BLOCK)).mean()),
            "high_at_login": float((login > config.RISK_BLOCK).mean()),
            "terminated_any": float((R.max(axis=1) > config.RISK_BLOCK).mean())}
