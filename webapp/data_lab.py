"""Страница «Анализ данных»: загрузка реального датасета и полный пересчёт.

Перетащите CSV/ZIP OULAD, EdNet или ASSISTments → программа проверяет формат,
приводит данные к журналу LMS, внедряет атаки, обучает модели, считает риски,
прогоняет симуляцию атак и строит отчёты. После успешного расчёта набор
становится АКТИВНЫМ: модель онлайн-мониторинга, метрики, риски и рекомендации
на всех страницах сайта сразу берутся из него.

Файлы любого размера (полный OULAD studentVle.csv ≈ 450 МБ) пишутся сразу на диск
и читаются частями — память сервера не зависит от размера загрузки.
"""
from __future__ import annotations

import csv
import shutil
import threading
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, jsonify, redirect, render_template, request, send_from_directory, session

from lmssec import active, config, i18n
from lmssec.build import build_dataset
from lmssec.data import adapters, generator

bp = Blueprint("lab", __name__)

UPLOADS = config.DATA_DIR / "uploads"
JOBS: dict[str, dict] = {}
_RUN_LOCK = threading.Lock()          # один расчёт за раз: обучение занимает все ядра

KINDS = {
    "oulad": {"title": "OULAD"},
    "ednet": {"title": "EdNet"},
    "assist": {"title": "ASSISTments"},
}
# этапы для индикатора: (код этапа из сборки, ключ перевода)
STAGES = ["check", "load", "inject", "features", "train", "risks", "sim", "report", "done"]


def _lang():
    lg = request.cookies.get("lang", i18n.DEFAULT)
    return lg if lg in i18n.LANGS else i18n.DEFAULT


def _t(key, **kw):
    return i18n.t(key, _lang(), **kw)


def _admin():
    if session.get("stage") != "ok" or session.get("role") != "admin":
        abort(403)


# ------------------------------------------------------------------ разбор загруженных файлов
def _header_bytes(raw: bytes) -> set[str]:
    first = raw.split(b"\n", 1)[0].decode("utf-8", "replace").strip().lstrip("﻿")
    try:
        return {c.strip().strip('"') for c in next(csv.reader([first]))}
    except StopIteration:
        return set()


def _header_file(p: Path) -> set[str]:
    with open(p, "rb") as f:
        return _header_bytes(f.read(65536))


def _role(kind: str, cols: set[str]) -> str | None:
    """Какой это файл для данного датасета (или None — не подходит)."""
    if kind == "oulad":
        if {"id_student", "id_site", "date", "sum_click"} <= cols:
            return "studentVle"
        if {"id_site", "activity_type"} <= cols:
            return "vle"
    elif kind == "ednet":
        if {"timestamp", "question_id", "elapsed_time"} <= cols:
            return "kt1"
        if {"question_id", "correct_answer"} <= cols:
            return "questions"
    elif kind == "assist":
        if cols & adapters.ASSIST_USER_COLS and "correct" in cols:
            return "assist"
    return None


NEED = {"oulad": "id_student, id_site, date, sum_click",
        "ednet": "timestamp, question_id, user_answer, elapsed_time",
        "assist": "user_id (studentId), problem_id, correct"}


def _place(kind: str, role: str, name: str, root: Path, n: int) -> Path:
    if kind == "oulad":
        return root / "oulad" / ("studentVle.csv" if role == "studentVle" else "vle.csv")
    if kind == "ednet":
        if role == "questions":
            return root / "ednet" / "questions.csv"
        stem = Path(name).stem
        fn = stem if stem[:1] == "u" and stem[1:].isdigit() else f"u{n}"
        return root / "ednet" / "KT1" / f"{fn}.csv"
    return root / "assistments" / "data.csv"


def _receive(kind: str, files, root: Path) -> dict:
    """Сохраняет файлы на диск (ZIP распаковывает потоково) и раскладывает их для загрузчиков."""
    incoming = root / "_in"
    incoming.mkdir(parents=True, exist_ok=True)
    placed, n, total = {}, 0, 0
    for f in files:
        name = Path(f.filename or "").name
        if not name:
            continue
        low = name.lower()
        tmp = incoming / f"{n}_{name}"
        f.save(tmp)                                   # на диск частями, без чтения целиком в память
        total += tmp.stat().st_size
        if low.endswith(".zip"):
            with zipfile.ZipFile(tmp) as z:
                for m in z.infolist():
                    mn = m.filename
                    if m.is_dir() or not mn.lower().endswith(".csv") or "__MACOSX" in mn:
                        continue
                    with z.open(m) as src:
                        role = _role(kind, _header_bytes(src.read(65536)))
                    if role is None:
                        continue
                    n += 1
                    dst = _place(kind, role, Path(mn).name, root, n)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(m) as src, open(dst, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
                    placed.setdefault(role, []).append(Path(mn).name)
            tmp.unlink()
        elif low.endswith(".csv"):
            role = _role(kind, _header_file(tmp))
            if role is None:
                tmp.unlink()
                continue
            n += 1
            dst = _place(kind, role, name, root, n)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(tmp, dst)
            placed.setdefault(role, []).append(name)
        else:
            tmp.unlink()
    shutil.rmtree(incoming, ignore_errors=True)
    main = {"oulad": "studentVle", "ednet": "kt1", "assist": "assist"}[kind]
    if main not in placed:
        raise ValueError(_t("lab.err.cols", cols=NEED[kind]))
    return {"files": placed, "bytes": total}


# ------------------------------------------------------------------ расчёт
def _run(job_id: str):
    j = JOBS[job_id]
    t0 = time.time()

    def step(s):
        if s in STAGES:
            j["stage"] = max(j["stage"], STAGES.index(s))

    try:
        with _RUN_LOCK:
            root, kind = j["root"], j["kind"]
            step("load")
            if kind == "oulad":
                df = adapters.load_oulad(root / "oulad", max_users=j["max_users"])
            elif kind == "ednet":
                df = adapters.load_ednet(root / "ednet", max_users=j["max_users"])
            else:
                df = adapters.load_assistments(root / "assistments", max_users=j["max_users"])
            j["info"] = {"users": int(df.user_id.nunique()), "events": int(len(df))}
            step("inject")
            ev, train_end = generator.inject_attacks(df)
            build_dataset(ev, train_end, j["slug"], j["title"], source=kind, progress=step)
            active.set_active(j["slug"])              # новый набор сразу становится активным
            j["status"] = "done"
    except Exception as e:   # понятная причина для пользователя + след для отладки
        j["status"] = "error"
        j["error"] = f"{type(e).__name__}: {e}"
        j["trace"] = traceback.format_exc(limit=4)
    finally:
        j["seconds"] = round(time.time() - t0, 1)
        shutil.rmtree(j["root"], ignore_errors=True)  # исходные файлы не храним


# ------------------------------------------------------------------ страницы и API
def _view(d: Path | None) -> dict | None:
    """Всё, что нужно странице для показа результатов набора."""
    if d is None:
        return None
    import pandas as pd
    s = active.summary(d)
    m = pd.read_csv(d / "metrics.csv")
    a = pd.read_csv(d / "detection_by_attack.csv")
    sim = None
    if (d / "attack_simulation.csv").exists():
        sd = pd.read_csv(d / "attack_simulation.csv")
        app = sd[sd.applicable == 1] if "applicable" in sd else sd
        sim = {"ok": int(app.ok.sum()), "n": len(app), "na": len(sd) - len(app)}
    return {"s": s, "metrics": m.to_dict("records"), "att": a.to_dict("records"), "sim": sim}


@bp.route("/soc/data")
def page():
    _admin()
    d = active.active_dir()
    running = [j for j in JOBS.values() if j["status"] == "running"]
    return render_template("data_lab.html", kinds=KINDS, view=_view(d), datasets=active.list_datasets(),
                           running=running[0]["id"] if running else None, stages=[_t(f"lab.stage.{s}") for s in STAGES],
                           js_i18n={k: i18n.t(k, _lang()) for k in i18n.S if k.startswith(("lab.", "atk."))})


@bp.route("/soc/data/upload", methods=["POST"])
def upload():
    _admin()
    kind = request.form.get("kind")
    if kind not in KINDS:
        return jsonify(error=_t("lab.err.kind")), 400
    if any(j["status"] == "running" for j in JOBS.values()):
        return jsonify(error=_t("lab.err.busy")), 409
    files = request.files.getlist("files")
    if not files:
        return jsonify(error=_t("lab.err.nofiles")), 400
    try:
        max_users = max(20, min(5000, int(request.form.get("max_users", 800))))
    except ValueError:
        max_users = 800
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = f"{kind}-{stamp}"
    root = UPLOADS / slug
    try:
        got = _receive(kind, files, root)
    except (ValueError, zipfile.BadZipFile) as e:
        shutil.rmtree(root, ignore_errors=True)
        return jsonify(error=str(e) if isinstance(e, ValueError) else _t("lab.err.zip")), 400
    title = f"{KINDS[kind]['title']} · {datetime.now():%d.%m %H:%M}"
    JOBS[slug] = {"id": slug, "slug": slug, "kind": kind, "title": title, "status": "running", "stage": 1,
                  "root": root, "max_users": max_users, "info": {}, "files": got["files"],
                  "size_mb": round(got["bytes"] / 1e6, 1)}
    threading.Thread(target=_run, args=(slug,), daemon=True).start()
    return jsonify(job=slug)


@bp.route("/soc/data/status/<job_id>")
def status(job_id):
    _admin()
    j = JOBS.get(job_id) or abort(404)
    return jsonify({k: j.get(k) for k in ("id", "title", "status", "stage", "info", "error", "seconds", "size_mb", "files")}
                   | {"stages": [_t(f"lab.stage.{s}") for s in STAGES]})


@bp.route("/soc/data/activate/<slug>", methods=["POST"])
def activate(slug):
    _admin()
    try:
        active.set_active(slug)
    except (ValueError, FileNotFoundError):
        abort(404)
    return redirect("/soc/data")


@bp.route("/soc/data/delete/<slug>", methods=["POST"])
def delete(slug):
    _admin()
    if slug == active.DEFAULT or slug == active.active_slug():
        abort(400)                                    # синтетику и активный набор не удаляем
    try:
        d = active.dataset_dir(slug)
    except ValueError:
        abort(404)
    shutil.rmtree(d, ignore_errors=True)
    return redirect("/soc/data")


@bp.route("/soc/data/file/<slug>/<name>")
def file(slug, name):
    _admin()
    if "/" in name or not name.endswith((".png", ".md", ".csv")):
        abort(404)
    try:
        d = active.dataset_dir(slug)
    except ValueError:
        abort(404)
    return send_from_directory(d, name, as_attachment=not name.endswith(".png"))
