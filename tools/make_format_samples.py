"""Файлы-образцы в ТОЧНЫХ форматах публичных датасетов — для проверки загрузки.

Это не настоящие данные (их нужно скачать с сайтов датасетов), а копии их
структуры: те же файлы, колонки, типы, кодировки и особенности:
  * OULAD  — anonymisedData.zip: 7 CSV (studentVle.csv, vle.csv, studentInfo.csv, …),
             отрицательные даты (активность до старта курса), несколько курсов;
  * EdNet  — KT1: папка с u<id>.csv (timestamp в мс, elapsed_time в мс) + contents/questions.csv;
  * ASSISTments 2009 skill-builder — latin-1, без времени, ms_first_response бывает отрицательным;
  * ASSISTments 2017 — колонки studentId, problemId, startTime (секунды Unix), timeTaken (секунды).

    python tools/make_format_samples.py out_dir
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ACT = ["oucontent", "resource", "url", "homepage", "subpage", "forumng", "quiz", "glossary", "ouwiki", "page",
       "oucollaborate", "dataplus", "externalquiz", "questionnaire", "folder", "sharedsubpage"]
ACT_P = np.array([30, 20, 12, 10, 9, 8, 4, 1, 1.5, 1, 1, .5, .5, .5, .5, .5])


def oulad(out: Path, n_students=3000, seed=7):
    rng = np.random.default_rng(seed)
    mods = [("AAA", "2013J"), ("BBB", "2014B"), ("DDD", "2013J"), ("FFF", "2014J")]
    courses = pd.DataFrame([(m, p, int(rng.integers(234, 270))) for m, p in mods],
                           columns=["code_module", "code_presentation", "module_presentation_length"])
    vle = []
    for m, p in mods:
        for k in range(300):
            vle.append((int(500000 + len(vle)), m, p, rng.choice(ACT, p=ACT_P / ACT_P.sum()), "", ""))
    vle = pd.DataFrame(vle, columns=["id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to"])
    students = rng.choice(np.arange(6000, 2_700_000), n_students, replace=False)
    info, reg, rows = [], [], []
    for s in students:
        m, p = mods[rng.integers(len(mods))]
        info.append((m, p, int(s), rng.choice(["M", "F"]), "Scotland", "HE Qualification", "50-60%", "0-35", 0, 60,
                     "N", rng.choice(["Pass", "Fail", "Withdrawn", "Distinction"], p=[.4, .2, .3, .1])))
        reg.append((m, p, int(s), int(rng.integers(-60, -5)), ""))
        sites = vle[(vle.code_module == m)].id_site.values
        days = np.sort(rng.choice(np.arange(-18, 260), size=int(rng.integers(25, 120)), replace=False))
        for d in days:
            for site in rng.choice(sites, size=int(rng.integers(1, 7)), replace=False):
                rows.append((m, p, int(s), int(site), int(d), int(rng.geometric(0.35))))
    sv = pd.DataFrame(rows, columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
    ass = pd.DataFrame([(m, p, 1750 + i, "TMA", 19 + 30 * i, 10.0) for i, (m, p) in enumerate(mods)],
                       columns=["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"])
    k = min(500, len(students))
    sa = pd.DataFrame({"id_assessment": 1750, "id_student": students[:k], "date_submitted": 18, "is_banked": 0,
                       "score": rng.integers(40, 100, k)})
    out.mkdir(parents=True, exist_ok=True)
    z = out / "anonymisedData.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in [("courses.csv", courses), ("assessments.csv", ass), ("vle.csv", vle),
                         ("studentInfo.csv", pd.DataFrame(info, columns=["code_module", "code_presentation", "id_student", "gender", "region", "highest_education", "imd_band", "age_band", "num_of_prev_attempts", "studied_credits", "disability", "final_result"])),
                         ("studentRegistration.csv", pd.DataFrame(reg, columns=["code_module", "code_presentation", "id_student", "date_registration", "date_unregistration"])),
                         ("studentAssessment.csv", sa), ("studentVle.csv", sv)]:
            zf.writestr(name, df.to_csv(index=False))
    sv.to_csv(out / "studentVle.csv", index=False)
    return z, len(sv)


def ednet(out: Path, n_users=500, seed=8):
    rng = np.random.default_rng(seed)
    qs = pd.DataFrame({"question_id": [f"q{i}" for i in range(1, 2001)], "bundle_id": [f"b{i}" for i in range(1, 2001)],
                       "explanation_id": [f"e{i}" for i in range(1, 2001)], "correct_answer": rng.choice(list("abcd"), 2000),
                       "part": rng.integers(1, 8, 2000), "tags": "1;2;179", "deployed_at": 1558069727000})
    z = out / "EdNet-KT1-sample.zip"
    n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("contents/questions.csv", qs.to_csv(index=False))
        for u in rng.choice(np.arange(1, 840000), n_users, replace=False):
            k = int(rng.integers(60, 400))
            sessions = np.sort(rng.integers(1_514_764_800_000, 1_575_158_400_000, size=max(4, -(-k // 25))))
            ts = np.sort(np.concatenate([s + np.cumsum(rng.integers(15_000, 70_000, 25)) for s in sessions]))[:k]
            qid = rng.choice(qs.question_id, k)
            ok = rng.random(k) < rng.uniform(.4, .8)
            ans = np.where(ok, qs.set_index("question_id").correct_answer.loc[qid].values, rng.choice(list("abcd"), k))
            d = pd.DataFrame({"timestamp": ts, "solving_id": np.arange(1, k + 1), "question_id": qid,
                              "user_answer": ans, "elapsed_time": rng.integers(8_000, 90_000, k)})
            zf.writestr(f"KT1/u{u}.csv", d.to_csv(index=False))
            n += k
    return z, n


def assist2009(out: Path, n_users=900, seed=9):
    rng = np.random.default_rng(seed)
    rows, oid = [], 20_000_000
    for u in rng.choice(np.arange(64000, 97000), n_users, replace=False):
        for _ in range(int(rng.integers(60, 260))):
            oid += int(rng.integers(1, 40))
            rows.append((oid, 33000 + int(rng.integers(0, 400)), int(u), 30000 + int(rng.integers(0, 9000)),
                         int(rng.integers(50000, 89000)), 1, int(rng.random() < .65), int(rng.integers(1, 4)),
                         int(rng.integers(-2000, 120000)), "tutor", "algebra", 7000, 1, 1, "MasterySequence", 7000,
                         int(rng.integers(1, 200)), rng.choice(["Équation Solving", "Area Trapezoid", "Box and Whisker"]),
                         22000, 73, int(rng.integers(0, 3)), 3, 32.0, 30000, 0, "", 0, "", 1, 1))
    cols = ["order_id", "assignment_id", "user_id", "assistment_id", "problem_id", "original", "correct",
            "attempt_count", "ms_first_response", "tutor_mode", "answer_type", "sequence_id", "student_class_id",
            "position", "type", "base_sequence_id", "skill_id", "skill_name", "teacher_id", "school_id", "hint_count",
            "hint_total", "overlap_time", "template_id", "answer_id", "answer_text", "first_action", "bottom_hint",
            "opportunity", "opportunity_original"]
    f = out / "skill_builder_data.csv"
    pd.DataFrame(rows, columns=cols).to_csv(f, index=False, encoding="latin-1")
    return f, len(rows)


def assist2017(out: Path, n_users=600, seed=10):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, n_users + 1):
        t = 1_473_000_000 + int(rng.integers(0, 3_000_000))
        for _ in range(int(rng.integers(80, 300))):
            t += int(rng.integers(20, 200)) + (int(rng.integers(36_000, 400_000)) if rng.random() < .05 else 0)
            taken = int(rng.integers(5, 180))
            rows.append((u, "ASSISTments", 1, t, t + taken, taken, int(rng.integers(1, 3000)),
                         int(rng.random() < .6), "skillname", int(rng.integers(1, 4)), 0, 0))
    f = out / "anonymized_full_release_competition_dataset.csv"
    pd.DataFrame(rows, columns=["studentId", "MiddleSchoolId", "InferredGender", "startTime", "endTime", "timeTaken",
                                "problemId", "correct", "skill", "attemptCount", "hintCount", "bottomHint"]).to_csv(f, index=False)
    return f, len(rows)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out.mkdir(parents=True, exist_ok=True)
    for fn in (oulad, ednet, assist2009, assist2017):
        p, n = fn(out)
        print(f"{p.name}: {n:,} rows, {p.stat().st_size / 1e6:.1f} MB")
