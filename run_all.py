"""Запуск всех экспериментов диссертации одной командой.

    python run_all.py              # синтетика + найденные в data/ реальные датасеты + общие замеры
    python run_all.py --quick      # быстрый прогон для проверки

Каждый набор данных считается в results/datasets/<имя>/ (метрики, графики kk/ru, модель,
риски, симуляция атак, отчёты REPORT_kk.md / REPORT_ru.md). Если в data/ есть реальный
датасет, активным (тем, что показывает сайт) становится он; иначе — синтетика.
Общие для всех наборов замеры (постквантовое шифрование, большие данные) — в results/.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from lmssec import active, config
from lmssec.build import build_dataset
from lmssec.crypto import benchmark
from lmssec.data import adapters, generator, stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="уменьшенный прогон для проверки")
    ap.add_argument("--skip-bigdata", action="store_true")
    args = ap.parse_args()
    out = config.RESULTS_DIR
    out.mkdir(exist_ok=True)
    t0 = time.time()

    print("=" * 70, "\nОбщие замеры: постквантовый канал\n" + "=" * 70)
    benchmark.run(out, n=100 if args.quick else 300)
    if not args.skip_bigdata:
        print("=" * 70, "\nОбщие замеры: обработка больших данных (объём полного OULAD)\n" + "=" * 70)
        stream.benchmark(out, n_rows=1_000_000 if args.quick else stream.OULAD_ROWS)

    print("=" * 70, "\nНабор данных: синтетический журнал LMS\n" + "=" * 70)
    ev, _ = generator.generate(n_users=200 if args.quick else config.N_USERS)
    te = pd.Timestamp(config.START_DATE) + pd.Timedelta(days=config.TRAIN_DAYS)
    build_dataset(ev, te, "synthetic", "Synthetic", source="synthetic", verbose=True)
    first_real = None

    for name, df in adapters.load_available():
        slug = name.lower()
        print("=" * 70, f"\nНабор данных: {name} (data/)\n" + "=" * 70)
        ev_r, te_r = generator.inject_attacks(df)
        build_dataset(ev_r, te_r, slug, name, source=slug, verbose=True)
        first_real = first_real or slug

    act = first_real or "synthetic"
    active.set_active(act)
    print(f"\nАктивный набор данных: {act}.  Готово за {time.time() - t0:.0f} с.  Результаты: {out}")


if __name__ == "__main__":
    main()
