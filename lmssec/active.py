"""Наборы данных и «активный» набор.

Каждый эксперимент хранится в своей папке results/datasets/<slug>/:
    summary.json, metrics.csv, detection_by_attack.csv, threshold_sweep.csv, alerts.csv,
    ueba_model.joblib, *_kk.png / *_ru.png, risk_register.csv, risk_summary.json,
    attack_simulation.csv, REPORT_kk.md, REPORT_ru.md
Активный набор (results/active.json) определяет всё, что показывает сайт:
модель онлайн-мониторинга, метрики, риски, рекомендации и отчёты.
После успешной загрузки датасета на странице «Анализ данных» активным
становится он — и все цифры на сайте пересчитываются по нему.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config

DATASETS = config.RESULTS_DIR / "datasets"
ACTIVE_FILE = config.RESULTS_DIR / "active.json"
DEFAULT = "synthetic"


def dataset_dir(slug: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", slug or ""):
        raise ValueError("bad dataset id")
    return DATASETS / slug


def is_ready(d: Path) -> bool:
    return (d / "summary.json").exists() and (d / "metrics.csv").exists() and (d / "ueba_model.joblib").exists()


def active_slug() -> str:
    try:
        slug = json.loads(ACTIVE_FILE.read_text())["slug"]
        if is_ready(dataset_dir(slug)):
            return slug
    except (OSError, ValueError, KeyError):
        pass
    return DEFAULT


def active_dir() -> Path | None:
    d = dataset_dir(active_slug())
    return d if is_ready(d) else None


def set_active(slug: str) -> Path:
    d = dataset_dir(slug)
    if not is_ready(d):
        raise FileNotFoundError(f"dataset {slug} is not ready")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_FILE.write_text(json.dumps({"slug": slug}))
    return d


def stamp() -> float:
    """Метка изменения: меняется при смене активного набора или при его пересчёте."""
    d = active_dir()
    parts = [ACTIVE_FILE.stat().st_mtime if ACTIVE_FILE.exists() else 0.0]
    if d is not None:
        parts.append((d / "ueba_model.joblib").stat().st_mtime)
    return sum(parts) + hash(str(d)) % 1000 / 1e6


def summary(slug_or_dir) -> dict:
    d = slug_or_dir if isinstance(slug_or_dir, Path) else dataset_dir(slug_or_dir)
    try:
        return json.loads((d / "summary.json").read_text()) | {"slug": d.name}
    except (OSError, ValueError):
        return {"slug": d.name}


def list_datasets() -> list[dict]:
    """Все готовые наборы: сначала активный, затем по времени создания (новые выше)."""
    if not DATASETS.exists():
        return []
    act = active_slug()
    items = [summary(d) | {"active": d.name == act} for d in DATASETS.iterdir() if d.is_dir() and is_ready(d)]
    items.sort(key=lambda s: s.get("created", ""), reverse=True)
    items.sort(key=lambda s: not s["active"])     # устойчивая сортировка: активный — первым
    return items
