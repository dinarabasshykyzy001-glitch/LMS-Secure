"""Таблица 7а: протоколы А и В, правила E1/E2, бутстрэп, 5 начальных значений, случайный лес.

    python run_protocol_b.py                       # синтетический журнал
    python run_protocol_b.py --assist data/assistments
    python run_protocol_b.py --oulad data/oulad
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lmssec import config
from lmssec.data import adapters, generator
from lmssec.ueba import protocol_b as B

SEEDS = [42, 1, 2, 3, 4]


def load(kind, seed, folder):
    if kind == "synthetic":
        ev, _ = generator.generate(seed=seed)
        return ev, pd.Timestamp(config.START_DATE) + pd.Timedelta(days=config.TRAIN_DAYS)
    if kind == "oulad":
        df = adapters.load_oulad(Path(folder))             # выборка 800 студентов фиксирована (seed 42)
        return generator.inject_attacks(df, seed=seed)
    df = adapters.load_assistments(Path(folder))          # выборка 800 студентов фиксирована (seed 42)
    return generator.inject_attacks(df, seed=seed)


def evaluate(ev, te, seed, with_ci):
    fA, pA, _, _ = B.protocol_a(ev, te, seed)
    fB, pB, detB, baseB, thr, cal = B.protocol_b(ev, te, seed)
    y, u = fB.label.values, fB.user_id.values
    rows = {"Ensemble A": (fA.label.values, pA["Ensemble"], fA.user_id.values),
            "Ensemble B": (y, pB["Ensemble"], u), "LOF B": (y, pB["LOF"], u)}
    r = B.rules(fB)
    rows["E1"] = (y, r["E1"], u); rows["E2"] = (y, r["E2"], u)
    yg, pg = B.rf_groupkfold(fB, seed); rows["RF GroupKFold"] = (yg, pg, None)
    yt, pt = B.rf_time(fB, seed); rows["RF time"] = (yt, pt, None)
    out = {}
    for k, (yy, pp, uu) in rows.items():
        m = B.point(yy, pp)
        if with_ci and uu is not None:
            m["ci"] = B.cluster_bootstrap(uu, yy, pp, seed=seed)
        out[k] = m
    extra = {"test_days": len(fB), "attacks": int(y.sum()), "attack_users": int(fB[fB.label == 1].user_id.nunique()),
             "normal_test_users": int(fB[fB.label == 0].user_id.nunique()), "cal_start": str(cal.date()),
             "by_attack_B": fB.assign(p=pB["Ensemble"])[fB.label == 1].groupby("attack_type").p.agg(["mean", "size"]).round(3).to_dict()}
    return out, extra, (detB, baseB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assist", default=None, help="папка с CSV ASSISTments")
    ap.add_argument("--oulad", default=None, help="папка с CSV OULAD (studentVle.csv, vle.csv)")
    ap.add_argument("--out", default="results/protocol_b")
    a = ap.parse_args()
    kind = "assist" if a.assist else ("oulad" if a.oulad else "synthetic")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.time()
    for s in SEEDS:
        ev, te = load(kind, s, a.assist or a.oulad)
        m, extra, (det, base) = evaluate(ev, te, s, with_ci=(s == 42))
        res[s] = {"metrics": m, **extra}
        if s == 42 and kind == "synthetic":
            res[s]["per_action"] = B.per_action(ev, te, det, base)
        print(f"seed {s}: " + "; ".join(f"{k} F1={v['f1']:.3f}" for k, v in m.items()), f"({time.time() - t0:.0f} s)")
    rows = []
    for k in res[42]["metrics"]:
        m = res[42]["metrics"][k]; ci = m.get("ci", {})
        f1s = [res[s]["metrics"][k]["f1"] for s in SEEDS]
        fmt = lambda v, c, pct=False: (f"{v*100:.2f} [{c[0]*100:.1f}; {c[1]*100:.1f}]" if pct else f"{v:.3f} [{c[0]:.3f}; {c[1]:.3f}]") if c else (f"{v*100:.2f}" if pct else f"{v:.3f}")
        rows.append({"method": k, "recall": fmt(m["recall"], ci.get("recall")), "fpr_%": fmt(m["fpr"], ci.get("fpr"), True),
                     "f1": fmt(m["f1"], ci.get("f1")), "f1_5seeds": f"{np.mean(f1s):.3f} ± {np.std(f1s, ddof=1):.3f}",
                     "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / f"table7a_{kind}.csv", index=False)
    (out / f"protocol_b_{kind}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(tab.to_string(index=False))
    print(json.dumps({k: v for k, v in res[42].items() if k != "metrics"}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
