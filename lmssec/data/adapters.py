"""Загрузчики реальных датасетов OULAD, EdNet и ASSISTments в единую схему.

Где взять данные (скачиваются вручную):
  * OULAD       — https://analyse.kmi.open.ac.uk/open_dataset  → положить studentVle.csv
                  в data/oulad/
  * EdNet KT1   — https://github.com/riiid/ednet  → распаковать KT1 (файлы u*.csv)
                  в data/ednet/KT1/, файл contents/questions.csv в data/ednet/
  * ASSISTments — https://sites.google.com/site/assistmentsdata/  → любой CSV
                  (2009 skill_builder или 2012) положить в data/assistments/

Обогащение. Учебные датасеты не содержат сетевых атрибутов (IP, устройство)
и, в случае OULAD, точного времени суток. Эти поля восстанавливаются
детерминированно по идентификатору пользователя: каждому пользователю
закрепляются «домашние» IP и устройство, а время суток — из
индивидуального распределения. Это стандартный приём при использовании
learning-analytics данных для задач UEBA; в работе он описывается как
ограничение и как способ построения испытательного стенда.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .schema import COLUMNS


def _h(x, mod):
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16) % mod


def _user_ip(uid, k=0):
    sub = config.HOME_SUBNETS[_h(f"{uid}s{k}", len(config.HOME_SUBNETS))]
    return f"{sub}.{_h(f'{uid}a{k}', 254) + 1}.{_h(f'{uid}b{k}', 254) + 1}"


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Добавляет недостающие поля, события входа/выхода, метки."""
    df = df.copy()
    df["source"] = source
    df["ip"] = df["user_id"].map(lambda u: _user_ip(u, _h(u, 4) == 0 and 1 or 0))
    df["device"] = df["user_id"].map(lambda u: f"dev-{u}-0")
    df["success"] = 1
    df["label"] = 0
    df["attack_type"] = "none"
    for c in ("sum_click", "response_ms", "correct", "resource"):
        if c not in df:
            df[c] = 0 if c == "sum_click" else (np.nan if c != "resource" else "")
    df = df.sort_values(["user_id", "ts"])
    # сессия — непрерывная активность с паузами не более 30 минут
    gap = df.groupby("user_id")["ts"].diff().dt.total_seconds()
    df["session_id"] = ((gap.isna()) | (gap > 1800)).cumsum()
    first = df.groupby("session_id").head(1).copy()
    first["action"], first["ts"] = "login", first["ts"] - pd.Timedelta(seconds=5)
    first[["sum_click", "response_ms", "correct", "resource"]] = [0, np.nan, np.nan, ""]
    last = df.groupby("session_id").tail(1).copy()
    last["action"], last["ts"] = "logout", last["ts"] + pd.Timedelta(seconds=10)
    last[["sum_click", "response_ms", "correct", "resource"]] = [0, np.nan, np.nan, ""]
    out = pd.concat([first, df, last], ignore_index=True)
    return out[COLUMNS].sort_values(["ts", "user_id"]).reset_index(drop=True)


def _sessionize(users, days, base, rng, gaps=None, hour_spread=1.5):
    """Время событий для датасетов без времени суток: одна сессия на (пользователь, день).

    Начало сессии — личный привычный час (детерминированно по id) ± hour_spread ч;
    события идут подряд с паузами gaps (сек) или Exp(80 с) + 5 с.
    """
    users, days = np.asarray(users), np.asarray(days)
    n = len(users)
    if gaps is None:
        gaps = rng.exponential(80, n) + 5
    new = np.r_[True, (users[1:] != users[:-1]) | (days[1:] != days[:-1])]
    grp = np.cumsum(new) - 1
    start_h = np.array([9 + _h(u, 12) for u in users[new]]) + rng.normal(0, hour_spread, new.sum())
    start_s = np.clip(start_h, 0, 23.5) * 3600
    cum = np.asarray(gaps, dtype=float).copy()
    cum[new] = 0.0
    # накопленная сумма пауз внутри каждой сессии
    total = np.cumsum(cum)
    offs = total - np.maximum.accumulate(np.where(new, total, 0))
    secs = start_s[grp] + offs
    return base + pd.to_timedelta(days, unit="D") + pd.to_timedelta(secs, unit="s")


# Тип ресурса OULAD (vle.csv, колонка activity_type) → действие в журнале LMS
OULAD_ACTIVITY = {
    "resource": "download", "folder": "download",
    "quiz": "quiz_answer", "externalquiz": "quiz_answer", "questionnaire": "quiz_answer",
    "forumng": "forum_post", "ouwiki": "forum_post", "oucollaborate": "forum_post", "ouelluminate": "forum_post",
}


def load_oulad(folder: Path, max_users=800, seed=config.SEED) -> pd.DataFrame:
    """OULAD: studentVle.csv (обязательно) + vle.csv (по желанию — тогда известны типы ресурсов)."""
    # полный studentVle.csv — 10,6 млн строк: читаем частями (lmssec/data/stream.py),
    # чтобы расход памяти не зависел от размера файла
    from .stream import read_filtered, sample_users
    folder = Path(folder)
    path = folder / "studentVle.csv"
    rng = np.random.default_rng(seed)
    users = np.array(sorted(sample_users(path, max_users, seed)))
    vle = read_filtered(path, set(users.tolist())).copy()
    if vle.empty:
        raise ValueError("studentVle.csv: no rows")
    base = pd.Timestamp(config.START_DATE)
    vle["date"] -= vle["date"].min()
    # OULAD хранит только день. Время внутри дня восстанавливается как последовательная сессия:
    # начало — около привычного часа студента, обращения к ресурсам идут друг за другом
    # с паузами как у пользователей LMS (экспоненциально, в среднем ~80 с).
    vle = vle.sort_values(["id_student", "date"]).reset_index(drop=True)
    vle["ts"] = _sessionize(vle.id_student.values, vle.date.values, base, rng)
    action = pd.Series("view_content", index=vle.index)
    vf = folder / "vle.csv"
    if vf.exists():
        types = pd.read_csv(vf, usecols=["id_site", "activity_type"]).drop_duplicates("id_site")
        act = vle.id_site.map(types.set_index("id_site").activity_type.str.lower().map(OULAD_ACTIVITY))
        action = act.fillna("view_content")
    df = pd.DataFrame({"user_id": vle.id_student.values, "ts": vle.ts.values, "action": action.values,
                       "resource": "site" + vle.id_site.astype(str).values, "sum_click": vle.sum_click.values})
    return _finish(df, "oulad")


def load_ednet(folder: Path, max_users=800) -> pd.DataFrame:
    """EdNet KT1: файлы u<id>.csv (timestamp, solving_id, question_id, user_answer, elapsed_time) + questions.csv."""
    folder = Path(folder)
    files = sorted((folder / "KT1").glob("*.csv"), key=lambda f: f.name)[:max_users]
    answers = None
    q = folder / "questions.csv"
    if q.exists():
        answers = pd.read_csv(q, usecols=["question_id", "correct_answer"]).set_index("question_id")["correct_answer"]
    parts = []
    for i, f in enumerate(files):
        d = pd.read_csv(f)
        if not {"timestamp", "question_id", "elapsed_time"} <= set(d.columns):
            continue
        stem = f.stem
        d["user_id"] = int(stem[1:]) if stem[:1] == "u" and stem[1:].isdigit() else 10_000_000 + i
        parts.append(d)
    if not parts:
        raise ValueError("EdNet: no KT1 user files")
    d = pd.concat(parts, ignore_index=True)
    correct = np.nan
    if answers is not None and "user_answer" in d:
        correct = (d.user_answer.astype(str) == d.question_id.map(answers).astype(str)).astype(float)
    df = pd.DataFrame({
        "user_id": d.user_id, "ts": pd.to_datetime(d.timestamp, unit="ms"),
        "action": "quiz_answer", "resource": d.question_id.astype(str),
        "response_ms": pd.to_numeric(d.elapsed_time, errors="coerce"), "correct": correct,
    })
    return _finish(df, "ednet")


# варианты названий колонок в разных выпусках ASSISTments (2009, 2012, 2015, 2017)
ASSIST_ALIASES = {"studentId": "user_id", "problemId": "problem_id", "startTime": "start_time",
                  "endTime": "end_time", "timeTaken": "time_taken_s", "sequence_id": "problem_id_seq"}
ASSIST_USER_COLS = {"user_id", "studentId"}


def _read_any(f: Path, **kw) -> pd.DataFrame:
    try:
        return pd.read_csv(f, low_memory=False, **kw)
    except UnicodeDecodeError:
        return pd.read_csv(f, encoding="latin-1", low_memory=False, **kw)


def load_assistments(folder: Path, max_users=800, seed=config.SEED) -> pd.DataFrame:
    f = sorted(Path(folder).glob("*.csv"))[0]
    d = _read_any(f).rename(columns=ASSIST_ALIASES)
    if "problem_id" not in d and "problem_id_seq" in d:          # выпуск 2015: только sequence_id
        d["problem_id"] = d["problem_id_seq"]
    if not {"user_id", "correct"} <= set(d.columns):
        raise ValueError("ASSISTments: need user/student id and correct columns")
    d = d.dropna(subset=["user_id"])
    rng = np.random.default_rng(seed)
    uniq = d.user_id.unique()
    users = rng.choice(uniq, size=min(max_users, len(uniq)), replace=False)
    d = d[d.user_id.isin(users)].copy()
    ts = None
    if "start_time" in d:
        st = d.start_time
        ts = pd.to_datetime(st, unit="s", errors="coerce") if pd.api.types.is_numeric_dtype(st) \
            else pd.to_datetime(st, errors="coerce")
        if ts.notna().mean() < 0.5:
            ts = None
    if ts is None:
        # в выпуске 2009 нет времени: восстанавливаем порядок по номеру записи,
        # распределяя задания по учебным дням пользователя
        order = next((c for c in ("order_id", "problem_log_id", "log_id") if c in d), None)
        d = d.sort_values(["user_id", order] if order else ["user_id"], kind="stable").reset_index(drop=True)
        idx = d.groupby("user_id").cumcount()
        base = pd.Timestamp(config.START_DATE)
        rt0 = pd.to_numeric(d.get("ms_first_response", pd.Series(30000, index=d.index)), errors="coerce").abs()
        gaps = (rt0.fillna(30000).clip(1000, 600000) / 1000).values + rng.exponential(20, len(d)) + 3
        # ~25 заданий за учебный день, сессия — последовательность ответов
        ts = pd.Series(_sessionize(d.user_id.values, (idx // 25).values, base, rng, gaps=gaps), index=d.index)
    if "ms_first_response" in d:
        rt = pd.to_numeric(d.ms_first_response, errors="coerce").abs()
    elif "ms_first_response_time" in d:
        rt = pd.to_numeric(d.ms_first_response_time, errors="coerce").abs()
    elif "time_taken_s" in d:
        rt = pd.to_numeric(d.time_taken_s, errors="coerce").abs() * 1000
    else:
        rt = pd.Series(np.nan, index=d.index)
    prob = d.problem_id.astype(str) if "problem_id" in d else pd.Series("p", index=d.index)
    uid = pd.to_numeric(d.user_id, errors="coerce")
    if uid.isna().any():                                          # нечисловые id → числовые коды
        uid = pd.Series(pd.factorize(d.user_id)[0] + 1, index=d.index)
    df = pd.DataFrame({"user_id": uid.astype("int64").values, "ts": pd.to_datetime(ts).values,
                       "action": "quiz_answer", "resource": prob.values, "response_ms": rt.values,
                       "correct": (pd.to_numeric(d.correct, errors="coerce") >= 1).astype(float).values})
    return _finish(df.dropna(subset=["ts"]), "assist")


def load_available(data_dir: Path = config.DATA_DIR):
    """Загружает все найденные реальные датасеты. Пустой список — данных нет."""
    out = []
    if (data_dir / "oulad" / "studentVle.csv").exists():
        out.append(("OULAD", load_oulad(data_dir / "oulad")))
    if (data_dir / "ednet" / "KT1").exists():
        out.append(("EdNet", load_ednet(data_dir / "ednet")))
    if (data_dir / "assistments").exists() and list((data_dir / "assistments").glob("*.csv")):
        out.append(("ASSISTments", load_assistments(data_dir / "assistments")))
    return out
