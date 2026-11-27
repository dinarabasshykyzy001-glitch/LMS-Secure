"""Загрузчик реального EdNet KT4 (файлы u<id>.csv: timestamp, action_type, item_id, cursor_time,
source, user_answer, platform) в единую схему журнала.

Отличие от KT1: KT4 содержит все действия пользователя в приложении, поэтому
  * enter / play_video / play_audio → view_content,
  * respond → quiz_answer; время ответа = интервал от предыдущего действия пользователя,
  * служебные события интерфейса (pause, quit, erase_choice и т. п.) и платежи отбрасываются.

Разделение на обучение и тест — по каждому пользователю отдельно: активные дни
пользователя сдвигаются на целое число суток так, чтобы его медианный активный день
совпал с общей опорной датой. Тогда общая граница train_end делит историю каждого
пользователя пополам, и в тесте нет пользователей без обучающей истории («холодного старта»).
Сдвиг сохраняет время суток, порядок и интервалы между событиями.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .adapters import _finish

MAP = {"enter": "view_content", "play_video": "view_content", "play_audio": "view_content",
       "respond": "quiz_answer"}
ANCHOR = pd.Timestamp("2019-01-01")


def load_ednet_kt4(folder: Path, max_users=800, min_days=4, seed=config.SEED):
    """Возвращает (events, train_end, число пригодных пользователей)."""
    files = sorted(Path(folder).glob("u*.csv"), key=lambda f: f.name)
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=["timestamp", "action_type", "item_id"])
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d.timestamp, unit="ms")
        d = d.sort_values("ts")
        d["dt_ms"] = d.timestamp.diff()
        d = d[d.action_type.isin(MAP)]
        if d.ts.dt.normalize().nunique() < min_days:
            continue
        d["user_id"] = int(f.stem[1:])
        parts.append(d)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(parts), size=min(max_users, len(parts)), replace=False))
    out = []
    for i in pick:
        d = parts[i]
        days = np.sort(d.ts.dt.normalize().unique())
        shift = ANCHOR - pd.Timestamp(days[len(days) // 2])
        resp = (d.action_type == "respond").values
        out.append(pd.DataFrame({
            "user_id": d.user_id.values, "ts": (d.ts + shift).values,
            "action": d.action_type.map(MAP).values, "resource": d.item_id.astype(str).values,
            "response_ms": np.where(resp, d.dt_ms.clip(0, 3_600_000).values, np.nan),
            "correct": np.nan,
        }))
    df = pd.concat(out, ignore_index=True)
    return _finish(df, "ednet"), ANCHOR, len(parts)
