"""Оценка моделей UEBA: метрики точности и скорости, графики на двух языках (kk / ru).

Таблицы сохраняются с нейтральными (английскими) именами колонок и кодами атак —
перевод подставляется при построении графиков, отчётов и страниц.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .. import config
from ..i18n import LANGS, t
from .models import MODEL_NAMES

# Категориальная палитра (фиксированный порядок, проверена на различимость при дальтонизме)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#111111", "#555555", "#e2e2e2"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": INK, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.grid.axis": "y", "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "legend.frameon": False,
})

ATTACKS = ["account_takeover", "credential_stuffing", "credential_sharing", "bot_scraping", "exam_cheating",
           "privilege_abuse"]


def metrics_table(y, scores, preds, latency_ms):
    rows = []
    for n in MODEL_NAMES:
        tn, fp, fn, tp = confusion_matrix(y, preds[n], labels=[0, 1]).ravel()
        rows.append({
            "Model": n,
            "Precision": precision_score(y, preds[n], zero_division=0),
            "Recall": recall_score(y, preds[n], zero_division=0),
            "F1": f1_score(y, preds[n], zero_division=0),
            "ROC-AUC": roc_auc_score(y, scores[n]),
            "PR-AUC": average_precision_score(y, scores[n]),
            "FPR": fp / max(1, fp + tn),
            "TP": tp, "FP": fp, "FN": fn,
            "latency_us": latency_ms.get(n, np.nan) * 1000,
        })
    return pd.DataFrame(rows)


def per_attack(f_test, preds):
    """Доля обнаруженных user-day по типам атак; индекс — код атаки."""
    att = f_test[f_test.label == 1]
    tab = {n: pd.Series(preds[n], index=f_test.index).loc[att.index].groupby(att.attack_type).mean()
           for n in MODEL_NAMES}
    out = pd.DataFrame(tab)
    out["n"] = att.groupby(att.attack_type).size()
    out.index.name = "attack_type"
    return out.reindex([a for a in ATTACKS if a in out.index])


def scoring_latency(det, X, repeats=3):
    """Среднее время оценки одной записи каждой моделью (мс)."""
    Z = det.scaler.transform(X)
    res = {n: min(_timeit(lambda: det._raw(n, Z)) for _ in range(repeats)) / len(X) * 1000 for n in det.models}
    res["Ensemble"] = min(_timeit(lambda: det.score(X)) for _ in range(repeats)) / len(X) * 1000
    return res


def _timeit(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def supervised_reference(f_test, X_test, seed=42):
    """Верхняя граница: RandomForest с учителем, 5-fold CV (для сравнения)."""
    y = f_test.label.values
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    proba = cross_val_predict(rf, X_test, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {"Model": "RandomForest (supervised, CV)", "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba)}


def threshold_sweep(det, scores_ens, y, pcts=(97, 98, 98.5, 99, 99.3, 99.5, 99.7, 99.8, 99.9)):
    """Компромисс точность/полнота при разных порогах (порог берётся только из обучающих данных)."""
    rows = []
    for q in pcts:
        pr = (scores_ens > np.percentile(det.train_scores["Ensemble"], q)).astype(int)
        rows.append({"percentile": q, "Precision": precision_score(y, pr, zero_division=0),
                     "Recall": recall_score(y, pr), "F1": f1_score(y, pr), "alerts": int(pr.sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ графики (по одному файлу на язык)
def plot_all(y, scores, att, risk, sweep, out: Path, prefix=""):
    for lg in LANGS:
        plot_roc_pr(y, scores, out / f"{prefix}roc_pr_{lg}.png", lg)
        plot_per_attack(att, out / f"{prefix}detection_by_attack_{lg}.png", lg)
        plot_risk(risk, y, out / f"{prefix}risk_distribution_{lg}.png", lg)
        plot_sweep(sweep, out / f"{prefix}threshold_sweep_{lg}.png", lg)


def plot_roc_pr(y, scores, path, lg):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, n in enumerate(MODEL_NAMES):
        fpr, tpr, _ = roc_curve(y, scores[n])
        lw = 2.6 if n == "Ensemble" else 1.5
        ax[0].plot(fpr, tpr, color=COLORS[i], lw=lw, label=f"{n} (AUC={roc_auc_score(y, scores[n]):.3f})")
        p, r, _ = precision_recall_curve(y, scores[n])
        ax[1].plot(r, p, color=COLORS[i], lw=lw, label=f"{n} (AP={average_precision_score(y, scores[n]):.3f})")
    ax[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    ax[0].set(xlabel=t("ch.fpr", lg), ylabel=t("ch.tpr", lg), title=t("ch.roc", lg))
    ax[1].set(xlabel=t("ch.recall", lg), ylabel=t("ch.precision", lg), title=t("ch.pr", lg))
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_attack(att, path, lg):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    w, x = 0.16, np.arange(len(att))
    for i, n in enumerate(MODEL_NAMES):
        ax.bar(x + (i - 2) * w, att[n].values * 100, width=w - 0.02, color=COLORS[i], label=n)
    ax.set_xticks(x, [t(f"atk.{a}", lg) for a in att.index], fontsize=9)
    ax.set(ylabel=t("ch.detected", lg), ylim=(0, 105), title=t("ch.by_attack", lg))
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_risk(risk, y, path, lg):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 100, 41)
    ax.hist(risk[y == 0], bins=bins, color=COLORS[0], alpha=0.85, label=t("ch.normal", lg), density=True)
    ax.hist(risk[y == 1], bins=bins, color=COLORS[1], alpha=0.75, label=t("ch.attacks", lg), density=True)
    for v, txt in [(config.RISK_ALLOW, "MFA"), (config.RISK_BLOCK, t("ch.block", lg))]:
        ax.axvline(v, color=INK2, lw=1, ls="--")
        ax.text(v + 1, ax.get_ylim()[1] * 0.9, txt, color=INK2, fontsize=8)
    ax.set(xlabel="Risk score", ylabel=t("ch.density", lg), title=t("ch.risk", lg))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_sweep(sweep, path, lg):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, m in enumerate(["Precision", "Recall", "F1"]):
        ax.plot(sweep["percentile"], sweep[m], marker="o", ms=5, lw=2, color=COLORS[i], label=m)
    ax.set(xlabel=t("ch.thr_x", lg), ylabel=t("ch.value", lg), ylim=(0, 1.05), title=t("ch.thr", lg))
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
