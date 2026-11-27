"""Оценка рисков LMS: реестр угроз, матрица «вероятность × ущерб» 5×5 до и после мер защиты.

Методика (ISO/IEC 27005, NIST SP 800-30); результат — столбчатые графики до/после:
  риск R = L × I, где L — вероятность (1–5), I — ущерб (1–5);
  остаточная вероятность L' = L × (1 − e), где e — эффективность меры защиты.

Откуда берётся эффективность e:
  * "ueba"   — доля обнаруженных атак этого типа ансамблем UEBA в эксперименте
               (results/<набор>_detection_by_attack.csv);
  * "ueba+mfa" — UEBA и второй фактор независимы: e = 1 − (1 − e_ueba)(1 − e_mfa);
  * "test"   — мера проверена тестом или симуляцией атаки (результат 9/9 → e = 0,95);
  * "expert" — экспертная оценка (указывается явно, в эксперименте не измерялась).
Уровни: 1–4 низкий, 5–9 средний, 10–16 высокий, 20–25 критический.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import config
from ..i18n import LANGS, t

E_MFA = 0.90      # доля атак «знает пароль», которые останавливает TOTP (экспертно: нет доступа к телефону)
E_TEST = 0.95     # мера подтверждена тестом/симуляцией

#      id    угроза (kk, ru)                                   актив (kk, ru)                                L  I  мера (kk, ru)                                   источник e
THREATS = [
    ("T1", ("Аккаунтты басып алу (құпиясөздің ағуы, фишинг)", "Захват учётной записи (утечка пароля, фишинг)"),
     ("Студенттердің есептік жазбалары", "Учётные записи студентов"), 5, 4,
     ("UEBA + бейімделетін MFA (TOTP)", "UEBA + адаптивная MFA (TOTP)"), ("ueba+mfa", "account_takeover")),
    ("T2", ("Құпиясөзді іріктеу, credential stuffing", "Подбор паролей, credential stuffing"),
     ("Кіру жүйесі", "Система входа"), 5, 4,
     ("15 минутта 5 әрекеттен кейін бұғаттау, UEBA (IP бойынша), scrypt", "Блокировка после 5 попыток за 15 мин, UEBA (по IP), scrypt"),
     ("ueba+mfa", "credential_stuffing")),
    ("T3", ("Есептік жазбаны басқа адамға беру", "Передача учётной записи другому лицу"),
     ("Оқу нәтижелерінің шынайылығы", "Достоверность результатов обучения"), 4, 2,
     ("UEBA: қатар сеанстар, жаңа құрылғы", "UEBA: параллельные сессии, новое устройство"), ("ueba", "credential_sharing")),
    ("T4", ("Оқу материалдарын жаппай көшіру (бот)", "Массовое копирование учебных материалов (бот)"),
     ("Курстардың зияткерлік меншігі", "Интеллектуальная собственность курсов"), 4, 3,
     ("Үздіксіз аутентификация, сеансты тоқтату", "Непрерывная аутентификация, завершение сессии"), ("ueba", "bot_scraping")),
    ("T5", ("Тестте көшіру, жауаптардың ағуы", "Списывание, утечка ответов на тесты"),
     ("Академиялық адалдық", "Академическая честность"), 4, 4,
     ("UEBA: жауап жылдамдығы мен дәлдігі", "UEBA: скорость и точность ответов"), ("ueba", "exam_cheating")),
    ("T6", ("Бағаларды рұқсатсыз өзгерту", "Несанкционированное изменение оценок"),
     ("Бағалар журналы", "Журнал оценок"), 3, 5,
     ("Рөлдік қол жеткізу + UEBA + инцидент", "Ролевой доступ + UEBA + инцидент"), ("ueba", "privilege_abuse")),
    ("T7", ("Трафикті ұстап алу; «қазір жина — кейін аш» (HNDL)", "Перехват трафика; «собери сейчас — расшифруй потом» (HNDL)"),
     ("Тасымалдағы дербес деректер", "Персональные данные при передаче"), 3, 5,
     ("TLS 1.3, гибрид X25519 + ML-KEM-768, ML-DSA-65", "TLS 1.3, гибрид X25519 + ML-KEM-768, ML-DSA-65"), ("expert", 0.90)),
    ("T8", ("Құпиясөздер дерекқорының ағуы", "Утечка базы паролей"),
     ("Құпиясөз хэштері", "Хэши паролей"), 3, 4,
     ("scrypt (N=2¹⁴), тұз", "scrypt (N=2¹⁴), соль"), ("expert", 0.80)),
    ("T9", ("CSRF және кликджекинг", "CSRF и кликджекинг"),
     ("Пайдаланушы сеанстары", "Сессии пользователей"), 3, 3,
     ("CSRF токендері, CSP, X-Frame-Options", "CSRF-токены, CSP, X-Frame-Options"), ("test", None)),
    ("T10", ("Дербес деректердің сақтау орнынан ағуы", "Утечка персональных данных из хранилища"),
     ("Студенттердің ДД және бағалары", "ПДн и оценки студентов"), 2, 5,
     ("Конверттік шифрлау ML-KEM-768 + AES-256-GCM", "Конвертное шифрование ML-KEM-768 + AES-256-GCM"), ("expert", 0.80)),
    ("T11", ("TOTP кодын қайта пайдалану", "Повторное использование кода TOTP"),
     ("Екінші фактор", "Второй фактор"), 2, 3,
     ("Пайдаланылған кодтар тізімі", "Учёт использованных кодов"), ("test", None)),
]


def level(r: float) -> int:
    return 1 if r <= 4 else 2 if r <= 9 else 3 if r <= 16 else 4


def _detection(ddir: Path) -> pd.Series:
    """Доля обнаруженных атак ансамблем по типам — из эксперимента этого набора данных."""
    f = Path(ddir) / "detection_by_attack.csv"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(f, index_col=0)
    return d["Ensemble"] if "Ensemble" in d else pd.Series(dtype=float)


def build(ddir: Path) -> pd.DataFrame:
    det = _detection(ddir)
    rows = []
    for tid, name, asset, L, I, ctrl, (src, arg) in THREATS:
        if src == "ueba":
            e, how = float(det.get(arg, 0.0)), "experiment"
        elif src == "ueba+mfa":
            e_u = float(det.get(arg, 0.0))
            e, how = 1 - (1 - e_u) * (1 - E_MFA), "experiment+expert"
        elif src == "test":
            e, how = E_TEST, "test"
        else:
            e, how = float(arg), "expert"
        L1 = max(1.0, L * (1 - e))
        rows.append({"id": tid, "threat_kk": name[0], "threat_ru": name[1], "asset_kk": asset[0], "asset_ru": asset[1],
                     "L": L, "I": I, "R0": L * I, "control_kk": ctrl[0], "control_ru": ctrl[1],
                     "efficiency": round(e, 3), "source": how, "L1": round(L1, 2), "R1": round(L1 * I, 1),
                     "level0": level(L * I), "level1": level(L1 * I)})
    return pd.DataFrame(rows)


def summary(reg: pd.DataFrame) -> dict:
    r0, r1 = reg.R0.sum(), reg.R1.sum()
    return {"R0": float(r0), "R1": float(round(r1, 1)), "reduction": float(round(1 - r1 / r0, 3)),
            "high0": int((reg.level0 >= 3).sum()), "high1": int((reg.level1 >= 3).sum()),
            "by_level0": {int(k): int(v) for k, v in reg.level0.value_counts().items()},
            "by_level1": {int(k): int(v) for k, v in reg.level1.value_counts().items()}}


C_BEFORE, C_AFTER = "#9a9a9a", "#2a78d6"


def plot_bars(reg: pd.DataFrame, path: Path, lg: str):
    """Столбчатые графики: риск каждой угрозы до/после мер защиты и число угроз по уровням."""
    from ..ueba.evaluate import INK2  # общие настройки matplotlib
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [2.3, 1]})
    r = reg.sort_values("R0")
    y = np.arange(len(r))
    a1.barh(y + 0.2, r.R0, height=0.38, color=C_BEFORE, label=t("risk.before", lg))
    a1.barh(y - 0.2, r.R1, height=0.38, color=C_AFTER, label=t("risk.after", lg))
    for yi, v0, v1 in zip(y, r.R0, r.R1):
        a1.text(v0 + 0.3, yi + 0.2, f"{v0:g}", va="center", fontsize=7.5, color=INK2)
        a1.text(v1 + 0.3, yi - 0.2, f"{v1:g}".replace(".", ","), va="center", fontsize=7.5, color=INK2)
    a1.set_yticks(y, r.id)
    a1.set(xlim=(0, 25.5), xlabel=t("risk.axis.R", lg), title=t("risk.ch.threats", lg))
    a1.grid(axis="x", color="#e2e2e2")
    a1.grid(axis="y", visible=False)
    a1.legend(fontsize=8, loc="lower right")
    lv = [1, 2, 3, 4]
    b0 = [int((reg.level0 == k).sum()) for k in lv]
    b1 = [int((reg.level1 == k).sum()) for k in lv]
    x = np.arange(4)
    a2.bar(x - 0.2, b0, width=0.38, color=C_BEFORE, label=t("risk.before", lg))
    a2.bar(x + 0.2, b1, width=0.38, color=C_AFTER, label=t("risk.after", lg))
    for xi, v0, v1 in zip(x, b0, b1):
        a2.text(xi - 0.2, v0 + 0.1, str(v0), ha="center", fontsize=8)
        a2.text(xi + 0.2, v1 + 0.1, str(v1), ha="center", fontsize=8)
    a2.set_xticks(x, [t(f"risk.level.{k}", lg) for k in lv], fontsize=8.5)
    a2.set(ylabel=t("risk.ch.count", lg), title=t("risk.ch.levels", lg), ylim=(0, max(b0 + b1) + 1.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(ddir: Path, verbose=True):
    import json
    reg = build(ddir)
    reg.to_csv(ddir / "risk_register.csv", index=False)
    for lg in LANGS:
        plot_bars(reg, ddir / f"risk_bars_{lg}.png", lg)
    s = summary(reg)
    (ddir / "risk_summary.json").write_text(json.dumps(s, indent=2))
    if verbose:
        print(reg[["id", "threat_ru", "L", "I", "R0", "efficiency", "source", "L1", "R1"]].to_string(index=False))
        print(f"Суммарный риск: {s['R0']:.0f} → {s['R1']:.1f} (снижение {s['reduction']:.0%}); "
              f"высоких и критических: {s['high0']} → {s['high1']}")
    return reg, s
