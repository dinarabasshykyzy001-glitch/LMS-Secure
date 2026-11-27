"""Адаптивная (риск-ориентированная) многофакторная аутентификация.

Решение о входе принимается по оценке риска UEBA и простым жёстким правилам:
  risk < RISK_ALLOW            → ALLOW      (только пароль)
  RISK_ALLOW ≤ risk < BLOCK    → STEP_UP    (требуется TOTP)
  risk ≥ RISK_BLOCK            → STEP_UP + инцидент для SOC; при неверном TOTP — BLOCK
Жёсткие правила (не зависят от модели):
  * ≥ 5 неудачных попыток за 15 мин → временная блокировка учётной записи
  * преподаватели/администраторы → TOTP всегда (привилегированные роли)

Причины решения возвращаются кодами ("r:<правило>", "f:<признак>:<σ>"),
а не текстом: текст подставляется при показе на выбранном языке (lmssec/i18n.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .. import config

ALLOW, STEP_UP, BLOCK = "ALLOW", "STEP_UP", "BLOCK"


@dataclass
class Decision:
    action: str
    risk: float
    reasons: list = field(default_factory=list)
    incident: bool = False


def decide(risk: float, *, role="student", recent_fails=0, reasons=None) -> Decision:
    reasons = list(reasons or [])
    if recent_fails >= 5:
        return Decision(BLOCK, risk, reasons + ["r:fails5"], incident=True)
    if risk >= config.RISK_BLOCK:
        return Decision(STEP_UP, risk, reasons + ["r:high"], incident=True)
    if risk >= config.RISK_ALLOW:
        return Decision(STEP_UP, risk, reasons + ["r:mid"])
    if role in ("teacher", "admin"):
        return Decision(STEP_UP, risk, reasons + ["r:priv"])
    return Decision(ALLOW, risk, reasons)
