"""Сборка набора данных «под ключ»: журнал → UEBA → риски → симуляция атак → отчёты.

Используется и run_all.py, и страницей «Анализ данных», поэтому результат
загрузки через браузер ничем не отличается от расчёта из командной строки.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from . import active, config
from .i18n import LANGS, t
from .risk import register

STEPS = ["load", "inject", "features", "train", "risks", "sim", "report", "done"]


def build_dataset(events: pd.DataFrame, train_end, slug: str, title: str, *, source: str,
                  progress=None, verbose=False, run_sim=True) -> Path:
    """Считает всё для одного набора и кладёт в results/datasets/<slug>/. Возвращает папку."""
    from .ueba import pipeline
    step = progress or (lambda *_: None)
    ddir = active.dataset_dir(slug)
    tmp = ddir.with_name(ddir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        step("features")
        pipeline.run(events, train_end, title, tmp, source=source, verbose=verbose,
                     progress=lambda s: step(s))
        step("risks")
        register.run(tmp, verbose=verbose)
        if run_sim:
            step("sim")
            from .simrun import run_sim as _sim
            _sim(tmp)
        step("report")
        for lg in LANGS:
            write_report(tmp, lg)
        # атомарная замена: сайт никогда не видит наполовину посчитанный набор
        if ddir.exists():
            shutil.rmtree(ddir)
        tmp.rename(ddir)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    step("done")
    return ddir


# ------------------------------------------------------------------ отчёт
H = {
    "title": ("Эксперимент нәтижелері", "Результаты эксперимента"),
    "data": ("Деректер", "Данные"),
    "info": ("Пайдаланушылар: {u}; оқиғалар: {e}; бақылау күндері: {d}; тест: {td} күн, {tud} user-day, оның ішінде шабуылмен {a}.",
             "Пользователей: {u}; событий: {e}; дней наблюдений: {d}; тест: {td} дн., {tud} user-day, из них с атаками {a}."),
    "ueba": ("UEBA модельдерінің дәлдігі", "Точность моделей UEBA"),
    "by_attack": ("Шабуыл түрлері бойынша анықтау (ансамбль)", "Обнаружение по типам атак (ансамбль)"),
    "risk": ("Тәуекелдерді бағалау", "Оценка рисков"),
    "risk_sum": ("Жиынтық тәуекел: {a} → {b} (төмендеуі {c} %); жоғары және өте жоғары: {h0} → {h1}.",
                 "Суммарный риск: {a} → {b} (снижение {c} %); высоких и критических: {h0} → {h1}."),
    "sim": ("Шабуылдарды модельдеу", "Симуляция атак"),
    "pqc": ("Постквант қол алысу (барлық деректер жиынына ортақ)", "Постквантовое рукопожатие (общее для всех наборов)"),
    "big": ("Үлкен деректерді өңдеу (ортақ)", "Обработка больших данных (общее)"),
    "charts": ("Графиктер", "Графики"),
}


def _h(key, lg, **kw):
    s = H[key][0 if lg == "kk" else 1]
    return s.format(**kw) if kw else s


def _md(df):
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def write_report(ddir: Path, lg: str, root: Path = config.RESULTS_DIR) -> Path:
    s = json.loads((ddir / "summary.json").read_text())
    L = [f"# {_h('title', lg)}: {s.get('name', ddir.name)}", "",
         _h("info", lg, u=s.get("users"), e=f"{s.get('events', 0):,}".replace(",", " "), d=s.get("days"),
            td=s.get("test_days"), tud=s.get("test_user_days"), a=s.get("attack_user_days")), "",
         f"## {_h('ueba', lg)}", "", _md(pd.read_csv(ddir / "metrics.csv").round(3)), ""]
    att = pd.read_csv(ddir / "detection_by_attack.csv")
    att = pd.DataFrame({"": [t(f"atk.{a}", lg) for a in att.attack_type],
                        "Ensemble": (att.Ensemble * 100).round(1).astype(str) + " %", "n": att.n})
    L += [f"### {_h('by_attack', lg)}", "", _md(att), "",
          f"{_h('charts', lg)}: `roc_pr_{lg}.png`, `detection_by_attack_{lg}.png`, `risk_distribution_{lg}.png`, "
          f"`threshold_sweep_{lg}.png`", ""]
    if (ddir / "risk_register.csv").exists():
        r = pd.read_csv(ddir / "risk_register.csv")
        rs = json.loads((ddir / "risk_summary.json").read_text())
        L += [f"## {_h('risk', lg)}", "",
              _h("risk_sum", lg, a=int(rs["R0"]), b=rs["R1"], c=round(rs["reduction"] * 100), h0=rs["high0"], h1=rs["high1"]),
              "", _md(r[["id", f"threat_{lg}", "L", "I", "R0", "efficiency", "source", "L1", "R1"]]), "",
              f"{_h('charts', lg)}: `risk_bars_{lg}.png`", ""]
    if (ddir / "attack_simulation.csv").exists():
        d = pd.read_csv(ddir / "attack_simulation.csv")
        app = d[d.get("applicable", 1) == 1] if "applicable" in d else d
        L += [f"## {_h('sim', lg)}: {int(app.ok.sum())}/{len(app)}", "",
              _md(d[[f"scenario_{lg}", "result", "ok"]]), ""]
    if (root / "pqc_handshake.csv").exists():
        L += [f"## {_h('pqc', lg)}", "", _md(pd.read_csv(root / "pqc_handshake.csv").round(3)), ""]
    if (root / "bigdata_benchmark.csv").exists():
        L += [f"## {_h('big', lg)}", "", _md(pd.read_csv(root / "bigdata_benchmark.csv")), ""]
    out = ddir / f"REPORT_{lg}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return out
