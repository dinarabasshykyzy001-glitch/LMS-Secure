"""Потоковая обработка больших журналов (полный OULAD studentVle.csv — 10,6 млн строк, ~450 МБ).

Файл читается частями фиксированного размера, поэтому расход памяти не зависит
от размера файла. Агрегация по схеме map-reduce: каждая часть сворачивается
до сумм по (пользователь, день), затем частичные суммы объединяются.
"""
from __future__ import annotations

import json
import os
import sys

if sys.platform == "win32":
    resource = None
else:
    import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

OULAD_ROWS = 10_655_280          # число строк в studentVle.csv оригинального OULAD
CHUNK = 1_000_000


def sample_users(path, max_users, seed=config.SEED, chunksize=CHUNK):
    """Проход 1: только колонка id_student → список пользователей и выборка."""
    users = set()
    for ch in pd.read_csv(path, usecols=["id_student"], chunksize=chunksize):
        users.update(ch.id_student.unique().tolist())
    users = np.array(sorted(users))
    if max_users and max_users < len(users):
        users = np.random.default_rng(seed).choice(users, size=max_users, replace=False)
    return set(users.tolist())


def read_filtered(path, users, chunksize=CHUNK):
    """Проход 2: читаем частями и оставляем только строки выбранных пользователей."""
    parts = [ch[ch.id_student.isin(users)] for ch in pd.read_csv(path, chunksize=chunksize)]
    return pd.concat(parts, ignore_index=True)


def aggregate_daily(path, chunksize=CHUNK):
    """Map-reduce: суммарные клики и число действий по (пользователь, день) для всего файла."""
    acc = None
    rows = 0
    dtypes = {"id_student": "int32", "date": "int16", "sum_click": "int32"}
    for ch in pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, chunksize=chunksize):
        rows += len(ch)
        # компактный целочисленный ключ (пользователь, день) вместо MultiIndex — в разы меньше памяти
        key = ch.id_student.to_numpy("int64") * 1000 + (ch.date.to_numpy("int64") + 100)
        part = pd.DataFrame({"sum": ch.sum_click.to_numpy("int64"), "count": 1}).groupby(key).sum()
        acc = part if acc is None else pd.concat([acc, part]).groupby(level=0).sum()
    if acc is not None:
        acc.index = pd.MultiIndex.from_arrays([acc.index // 1000, acc.index % 1000 - 100], names=["id_student", "date"])
    return acc, rows


# ------------------------------------------------------------------ эксперимент
def make_file(path: Path, n_rows=OULAD_ROWS, n_users=32_593, seed=1):
    """Генерирует файл в формате studentVle.csv заданного размера (для замера; не для метрик точности)."""
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("code_module,code_presentation,id_student,id_site,date,sum_click\n")
        left = n_rows
        while left:
            k = min(CHUNK, left)
            # как в OULAD: в активный день студент открывает в среднем ~8 разных ресурсов
            pairs = k // 8 + 1
            stu = rng.integers(6_000, 6_000 + n_users, pairs)
            day = rng.integers(-25, 270, pairs)
            rep = rng.integers(0, pairs, k)
            df = pd.DataFrame({"code_module": rng.choice(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"], k),
                               "code_presentation": rng.choice(["2013B", "2013J", "2014B", "2014J"], k),
                               "id_student": stu[rep], "id_site": rng.integers(526_000, 1_100_000, k),
                               "date": day[rep], "sum_click": rng.geometric(0.3, k)})
            df.to_csv(f, header=False, index=False)
            left -= k
    return path


_CHILD = r"""
import json, resource, sys, time
sys.path.insert(0, {root!r})
import pandas as pd
from lmssec.data import stream
t = time.perf_counter()
if {mode!r} == "naive":
    df = pd.read_csv({path!r})
    agg = df.groupby(["id_student", "date"]).sum_click.agg(["sum", "count"])
    rows = len(df)
else:
    agg, rows = stream.aggregate_daily({path!r}, chunksize={chunk})
dt = time.perf_counter() - t
# VmHWM — пик памяти именно этого процесса (ru_maxrss на Linux наследуется от родителя через fork)
hwm = [l for l in open("/proc/self/status") if l.startswith("VmHWM")]
peak = int(hwm[0].split()[1]) / 1024 if hwm else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps({{"rows": rows, "groups": int(len(agg)), "seconds": dt, "peak_mb": peak}}))
"""


def _measure(mode, path, chunk=CHUNK):
    code = _CHILD.format(root=str(config.ROOT), mode=mode, path=str(path), chunk=chunk)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def benchmark(out: Path = config.RESULTS_DIR, n_rows=OULAD_ROWS, work: Path | None = None, verbose=True):
    """Сравнение: чтение файла целиком vs потоковая обработка частями (время и пиковая память)."""
    from ..i18n import LANGS, t
    import matplotlib.pyplot as plt
    work = work or (config.DATA_DIR / "bench")
    real = config.DATA_DIR / "oulad" / "studentVle.csv"
    if real.exists() and n_rows >= OULAD_ROWS:
        path, source = real, "OULAD"
    else:
        path, source = make_file(work / f"studentVle_{n_rows}.csv", n_rows), "generated"
    size_mb = os.path.getsize(path) / 1e6
    rows = []
    for mode, chunk in [("naive", 0), ("stream", 250_000), ("stream", 1_000_000)]:
        m = _measure(mode, path, chunk or CHUNK)
        rows.append({"mode": mode if mode == "naive" else f"stream_{chunk // 1000}k", "file": source,
                     "file_mb": round(size_mb, 1), "rows": m["rows"], "groups": m["groups"],
                     "seconds": round(m["seconds"], 2), "rows_per_s": round(m["rows"] / m["seconds"]),
                     "peak_mb": round(m["peak_mb"], 1)})
        if verbose:
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(out / "bigdata_benchmark.csv", index=False)
    for lg in LANGS:
        lab = {"naive": "pd.read_csv" if lg == "ru" else "pd.read_csv",
               "stream_250k": "250k", "stream_1000k": "1M"}
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        names = [lab[m] for m in df["mode"]]
        cols = ["#9a9a9a", "#2a78d6", "#2a78d6"]
        ax[0].bar(names, df.rows_per_s / 1e6, color=cols)
        ax[0].set(title=t("ch.bigdata", lg), ylabel=f"{t('ch.rows_s', lg)} (×10⁶)")
        ax[1].bar(names, df.peak_mb, color=cols)
        ax[1].set(title=t("ch.mem", lg), ylabel="MB")
        fig.tight_layout()
        fig.savefig(out / f"bigdata_benchmark_{lg}.png")
        plt.close(fig)
    if source == "generated" and path.exists():
        path.unlink()
    return df


if __name__ == "__main__":
    benchmark(n_rows=int(sys.argv[1]) if len(sys.argv) > 1 else OULAD_ROWS)
