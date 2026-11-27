"""Запуск симуляции атак для конкретного набора данных в отдельном процессе.

Отдельный процесс нужен, чтобы симуляция работала со своей временной базой
и своей моделью (LMS_MODEL) и не мешала работающему сайту.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import config


def run_sim(ddir: Path, timeout=900) -> bool:
    ddir = Path(ddir)
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ | {"LMS_MODEL": str(ddir / "ueba_model.joblib"), "LMS_DB": str(Path(tmp) / "sim.db"),
                            "LMS_DEMO": "1"}
        r = subprocess.run([sys.executable, str(config.ROOT / "attack_sim.py"), "--out", str(ddir), "--quiet"],
                           env=env, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("attack simulation failed: " + (r.stderr or r.stdout)[-800:])
    return True
