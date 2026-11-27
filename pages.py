"""Страницы «Риски» и «Рекомендации» (только для SOC). Всё считается по АКТИВНОМУ набору данных."""
from __future__ import annotations

from flask import Blueprint, abort, render_template, request, session

from lmssec import active, i18n
from lmssec.risk import recommendations, register

bp = Blueprint("pages", __name__)


def _admin():
    if session.get("stage") != "ok" or session.get("role") != "admin":
        abort(403)


def _lang():
    lg = request.cookies.get("lang", i18n.DEFAULT)
    return lg if lg in i18n.LANGS else i18n.DEFAULT


@bp.route("/soc/risks")
def risks():
    _admin()
    d = active.active_dir()
    if d is None:
        return render_template("risks.html", reg=[], s=None, lg=_lang(), ds=None, levels=[])
    reg = register.build(d)              # всегда свежий расчёт по detection_by_attack.csv активного набора
    s = register.summary(reg)
    levels = [{"k": k, "b": int((reg.level0 == k).sum()), "a": int((reg.level1 == k).sum())} for k in (1, 2, 3, 4)]
    rows = reg.sort_values("R0", ascending=False).to_dict("records")
    return render_template("risks.html", reg=rows, s=s, lg=_lang(), ds=active.summary(d), levels=levels,
                           lmax=max(1, max(max(x["b"], x["a"]) for x in levels)))


@bp.route("/soc/recs")
def recs():
    _admin()
    d = active.active_dir()
    items = sorted(recommendations.build(d), key=lambda r: (r["prio"], r["cost"])) if d else []
    return render_template("recs.html", items=items, lg=_lang(), ds=active.summary(d) if d else None)
