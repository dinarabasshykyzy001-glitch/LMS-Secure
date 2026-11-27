"""Полный цикл UEBA: базовые профили → признаки → обучение → оценка → файлы набора данных."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import config
from . import evaluate as E
from .features import build_baselines, extract, to_matrix
from .models import UEBADetector


def run(events: pd.DataFrame, train_end: pd.Timestamp, name: str, out: Path, *, source="synthetic",
        save_model=True, verbose=True, progress=None):
    """Обучает и оценивает UEBA на журнале events; всё сохраняет в папку out (папка набора данных)."""
    out.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    step = progress or (lambda *_: None)

    t0 = time.perf_counter()
    ev_train = events[events.ts < train_end]
    base = build_baselines(ev_train)
    f_train = extract(ev_train, base)
    # Онлайн-оценка в приложении идёт по неполным суткам (после входа, после каждого действия).
    # Чтобы такие «срезы» не выглядели аномальными, обучение дополняется префиксами суток.
    f_train = pd.concat([f_train, extract(prefix_snapshots(ev_train), base)], ignore_index=True)
    f_test = extract(events[events.ts >= train_end], base)
    t_feat = time.perf_counter() - t0
    if f_test.label.sum() == 0:
        raise ValueError("в тестовом периоде нет атак — журнал слишком короткий")
    log(f"[{name}] событий: {len(events):,}; user-day: обучение {len(f_train):,}, тест {len(f_test):,} "
        f"(атак {int(f_test.label.sum())}); признаки за {t_feat:.1f} с")
    step("train")

    X_train, X_test = to_matrix(f_train[f_train.label == 0]), to_matrix(f_test)
    det = UEBADetector().fit(X_train)
    scores, preds = det.score(X_test), det.predict(X_test)
    lat = E.scoring_latency(det, X_test)
    y = f_test.label.values

    tab = E.metrics_table(y, scores, preds, lat)
    tab_all = pd.concat([tab, pd.DataFrame([E.supervised_reference(f_test, X_test)])], ignore_index=True)
    att = E.per_attack(f_test, preds)
    tab_all.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    att.to_csv(out / "detection_by_attack.csv", float_format="%.4f")

    f_test = f_test.assign(risk=det.risk(X_test), score_ensemble=scores["Ensemble"], alert=preds["Ensemble"])
    sweep = E.threshold_sweep(det, scores["Ensemble"], y)
    sweep.to_csv(out / "threshold_sweep.csv", index=False, float_format="%.4f")
    E.plot_all(y, scores, att, f_test.risk.values, sweep, out)

    alerts = f_test[f_test.alert == 1].sort_values("risk", ascending=False).copy()
    alerts["reasons"] = [";".join(f"f:{k}:{v:+.1f}" for k, v in det.explain(x)) for x in to_matrix(alerts)]
    alerts[["user_id", "day", "risk", "attack_type", "label", "reasons"]].to_csv(
        out / "alerts.csv", index=False, float_format="%.1f")

    if save_model:
        # actions — какие типы действий были в обучающих данных: действия других типов
        # (например, тесты для OULAD, где есть только просмотры) этой моделью не оцениваются
        joblib.dump({"detector": det, "baseline": base, "train_end": train_end, "dataset": name,
                     "actions": sorted(ev_train.action.unique().tolist()),
                     # есть ли в обучающих ответах время и правильность (в OULAD — нет)
                     "has_rt": bool(ev_train.response_ms.notna().any()),
                     "has_correct": bool(ev_train.correct.notna().any()),
                     # профиль «обычной работы» на этой платформе: доли действий и типичная пауза
                     "action_mix": _action_mix(ev_train), **_rhythm(ev_train)},
                    out / "ueba_model.joblib")

    days = int((events.ts.max().normalize() - events.ts.min().normalize()).days) + 1
    summary = {"name": name, "source": source, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "users": int(events.user_id.nunique()), "events": int(len(events)), "days": days,
               "train_end": str(pd.Timestamp(train_end).date()),
               "test_days": int(events[events.ts >= train_end].ts.dt.normalize().nunique()),
               "train_user_days": int(len(f_train)), "test_user_days": int(len(f_test)),
               "attack_user_days": int(y.sum()),
               "fit_time_s": {k: round(v, 3) for k, v in det.fit_time.items()}, "feature_time_s": round(t_feat, 2)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    log(tab_all.round(3).to_string(index=False))
    log(att.round(3).to_string())
    return det, tab_all, att, f_test


def _action_mix(ev: pd.DataFrame) -> dict:
    a = ev.action[~ev.action.isin(["login", "logout", "login_fail"])]
    return {k: round(float(v), 4) for k, v in a.value_counts(normalize=True).items()} if len(a) else {}


def _rhythm(ev: pd.DataFrame) -> dict:
    """Типичный темп работы на платформе: пауза между действиями (без входа/выхода) и действий в день."""
    e = ev[~ev.action.isin(["login", "logout", "login_fail"])].sort_values("ts")
    gaps = e.groupby(["user_id", "session_id"]).ts.diff().dt.total_seconds().dropna()
    per_day = e.groupby([e.user_id, e.ts.dt.normalize()]).size()
    return {"gap_median": float(gaps.median()) if len(gaps) else 60.0,
            "actions_per_day": float(per_day.median()) if len(per_day) else 10.0}


def prefix_snapshots(ev: pd.DataFrame, seed=config.SEED) -> pd.DataFrame:
    """Срез каждого user-day по случайной точке: от одного события (только вход) до почти полного дня."""
    rng = np.random.default_rng(seed)
    e = ev.sort_values("ts").copy()
    day = e.ts.dt.normalize()
    pos = e.groupby([e.user_id, day]).cumcount()
    size = e.groupby([e.user_id, day]).ts.transform("size")
    keys = pd.MultiIndex.from_arrays([e.user_id, day]).unique()
    frac = pd.Series(rng.uniform(0, 1, len(keys)) ** 2, index=keys)   # чаще короткие срезы
    f = frac.reindex(pd.MultiIndex.from_arrays([e.user_id, day])).values
    keep = pos.values <= np.floor(f * (size.values - 1))
    return e[keep]
