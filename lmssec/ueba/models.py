"""Модели обнаружения аномалий UEBA и ансамблевая оценка риска.

Обучение — без учителя, только на «нормальном» обучающем периоде.
Каждая модель выдаёт оценку аномальности; оценки переводятся в
перцентили относительно обучающего распределения и усредняются —
получается risk score 0..100, который используется адаптивной
аутентификацией и центром мониторинга.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .. import config
from .features import FEATURES

SCALE_FLOOR = 0.1

MODEL_NAMES = ["IsolationForest", "OneClassSVM", "LOF", "Autoencoder", "Ensemble"]


class UEBADetector:
    def __init__(self, seed=config.SEED, threshold_pct=config.THRESHOLD_PERCENTILE):
        self.seed = seed
        self.threshold_pct = threshold_pct
        self.scaler = StandardScaler()
        self.models = {
            "IsolationForest": IsolationForest(n_estimators=300, max_samples=512, random_state=seed, n_jobs=-1),
            "OneClassSVM": OneClassSVM(kernel="rbf", nu=0.02, gamma="scale"),
            "LOF": LocalOutlierFactor(n_neighbors=35, novelty=True),
            "Autoencoder": MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="relu", alpha=1e-4,
                                        max_iter=300, early_stopping=True, random_state=seed),
        }
        self.train_scores = {}
        self.fit_time = {}

    # ---- оценки аномальности: больше = подозрительнее
    def _raw(self, name, Z):
        m = self.models[name]
        if name == "Autoencoder":
            return np.mean((m.predict(Z) - Z) ** 2, axis=1)
        return -m.score_samples(Z)

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.scaler.fit(X)
        # нижний порог разброса: признак, почти постоянный в обучающих данных (например, час
        # входа в датасете без времени), иначе давал бы «+50σ» при малейшем отклонении
        self.scaler.scale_ = np.maximum(self.scaler.scale_, SCALE_FLOOR)
        Z = self.scaler.transform(X)
        self.train_mean, self.train_std = Z.mean(0), Z.std(0) + 1e-9
        for name, m in self.models.items():
            t = time.perf_counter()
            if name == "OneClassSVM" and len(Z) > 6000:
                m.fit(Z[rng.choice(len(Z), 6000, replace=False)])
            elif name == "Autoencoder":
                m.fit(Z, Z)
            else:
                m.fit(Z)
            self.fit_time[name] = time.perf_counter() - t
            self.train_scores[name] = np.sort(self._raw(name, Z))
        raw_train = {n: self._raw(n, Z) for n in self.models}
        self.train_scores["Ensemble"] = np.sort(self._ensemble(raw_train))
        self.thresholds = {n: np.percentile(s, self.threshold_pct) for n, s in self.train_scores.items()}
        return self

    def _pct(self, name, s):
        ref = self.train_scores[name]
        return np.searchsorted(ref, s, side="right") / len(ref)

    def _ensemble(self, raw):
        # медиана перцентилей четырёх моделей: устойчива к «выбросу» одной модели
        # и не пропускает атаки, которые видят большинство детекторов
        return np.median([self._pct(n, raw[n]) for n in self.models], axis=0)

    def score(self, X):
        """Словарь {модель: оценка аномальности} для каждой строки X."""
        Z = self.scaler.transform(X)
        raw = {n: self._raw(n, Z) for n in self.models}
        raw["Ensemble"] = self._ensemble(raw)
        return raw

    def predict(self, X):
        return {n: (s > self.thresholds[n]).astype(int) for n, s in self.score(X).items()}

    def risk(self, X):
        """Risk score 0..100: перцентиль ансамблевой оценки относительно нормы."""
        ens = self.score(X)["Ensemble"]
        p = self._pct("Ensemble", ens)
        # Кусочно-линейная шкала по перцентилю нормы:
        #   0 .. MFA_PCT      → 0 .. RISK_ALLOW   (95 % обычных входов без 2-го фактора)
        #   MFA_PCT .. порог  → RISK_ALLOW .. RISK_BLOCK (запрашивается MFA)
        #   выше порога       → RISK_BLOCK .. 100 (тревога, блокировка)
        mfa_p, thr_p = 0.95, self.threshold_pct / 100
        thr, top = self.thresholds["Ensemble"], max(self.train_scores["Ensemble"][-1], self.thresholds["Ensemble"] + 1e-6)
        r = np.where(p < mfa_p, p / mfa_p * config.RISK_ALLOW,
            np.where(ens <= thr, config.RISK_ALLOW + (p - mfa_p) / (thr_p - mfa_p) * (config.RISK_BLOCK - config.RISK_ALLOW),
                     config.RISK_BLOCK + 10 + (ens - thr) / (top - thr + 1e-9) * 10))
        return np.clip(r, 0, 100)

    def explain(self, x_row, top=3):
        """Какие признаки сильнее всего отклоняются от нормы (для аналитика SOC)."""
        # для почти постоянных признаков (например, «новое устройство» в норме = 0)
        # ограничиваем знаменатель снизу, чтобы σ оставались интерпретируемыми
        z = (self.scaler.transform(x_row.reshape(1, -1))[0] - self.train_mean) / np.maximum(self.train_std, 0.25)
        z = np.clip(z, -50, 50)
        idx = np.argsort(-np.abs(z))[:top]
        return [(FEATURES[i], float(z[i])) for i in idx]

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
