"""Сквозная проверка: загрузка файлов в форматах OULAD / EdNet / ASSISTments через сайт.

Проверяется, что после загрузки набор становится активным и цифры на страницах
«Анализ данных», «Риски», «Рекомендации» берутся из него.
"""
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lab")
    os.environ["LMS_DB"] = str(tmp / "t.db")
    from lmssec import active, config
    if not active.is_ready(active.dataset_dir("synthetic")):
        pytest.skip("сначала python run_all.py")
    from webapp import app as A
    from lmssec.auth import totp
    A.DB = tmp / "t.db"
    A.init_db(reset=True)
    c = A.app.test_client()
    tok = lambda r: re.search(rb'name="_csrf" value="([^"]+)"', r.data).group(1).decode()
    r = c.get("/login")
    c.post("/login", data={"_csrf": tok(r), "username": "soc", "password": "Demo#2026"})
    sec = sqlite3.connect(A.DB).execute("select totp from users where username='soc'").fetchone()[0]
    r = c.get("/mfa")
    c.post("/mfa", data={"_csrf": tok(r), "code": totp.totp(sec)})
    before = active.active_slug()
    yield c, tok, A, tmp
    if active.is_ready(active.dataset_dir(before)):
        active.set_active(before)                       # вернуть исходный активный набор


def _upload(c, tok, kind, path, max_users=150):
    page = c.get("/soc/data")
    with open(path, "rb") as fh:
        r = c.post("/soc/data/upload", data={"_csrf": tok(page), "kind": kind, "max_users": str(max_users),
                                             "files": (fh, path.name)}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    job = r.get_json()["job"]
    for _ in range(900):
        st = c.get(f"/soc/data/status/{job}").get_json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "done", st.get("error")
    return job


def test_wrong_format_rejected(client):
    c, tok, A, tmp = client
    f = tmp / "bad.csv"
    f.write_text("a,b,c\n1,2,3\n")
    page = c.get("/soc/data")
    with open(f, "rb") as fh:
        r = c.post("/soc/data/upload", data={"_csrf": tok(page), "kind": "oulad", "files": (fh, "bad.csv")},
                   content_type="multipart/form-data")
    assert r.status_code == 400 and "id_student" in r.get_json()["error"]


@pytest.mark.parametrize("kind,maker", [("oulad", "oulad"), ("assist", "assist2017")])
def test_upload_switches_everything(client, kind, maker):
    import make_format_samples as M
    from lmssec import active
    c, tok, A, tmp = client
    out = tmp / maker
    out.mkdir(exist_ok=True)
    path, _ = (M.oulad(out, n_students=400) if maker == "oulad" else M.assist2017(out, n_users=200))
    job = _upload(c, tok, kind, path)
    assert active.active_slug() == job                          # новый набор стал активным
    c.get("/soc")                                               # сайт перезагрузил модель
    assert Path(A.MODEL).parent.name == job
    d = active.active_dir()
    for f in ("metrics.csv", "risk_register.csv", "attack_simulation.csv", "REPORT_kk.md", "REPORT_ru.md",
              "risk_bars_kk.png", "roc_pr_ru.png"):
        assert (d / f).exists(), f
    html = c.get("/soc/risks").data.decode()
    assert job in html or active.summary(d)["name"] in html     # страница рисков показывает новый набор
    assert c.get("/soc/recs").status_code == 200
    assert c.get(f"/soc/data/file/{job}/risk_bars_ru.png").status_code == 200
    import pandas as pd
    sim = pd.read_csv(d / "attack_simulation.csv")
    app = sim[sim.applicable == 1]
    assert app.ok.all(), app[app.ok == 0][["id", "result"]].to_dict("records")
