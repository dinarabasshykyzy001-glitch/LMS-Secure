"""Эксперимент на реальном EdNet KT4 с разделением истории каждого пользователя пополам.

    python run_kt4.py data/ednet_kt4      # папка с файлами u*.csv из KT4
"""
import sys
import time
from pathlib import Path

from lmssec import active
from lmssec.build import build_dataset
from lmssec.data import generator
from lmssec.data.ednet_kt4 import load_ednet_kt4

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/ednet_kt4")
t0 = time.time()
df, anchor, n_elig = load_ednet_kt4(folder)
print("eligible users:", n_elig, "| events:", len(df), "| users:", df.user_id.nunique())
start = df.ts.min().normalize()
n_days = int((df.ts.max().normalize() - start).days) + 1
share = ((anchor - start).days + 0.5) / n_days      # граница атак = опорная дата
ev, te = generator.inject_attacks(df, train_share=share)
assert te == anchor, (te, anchor)
build_dataset(ev, anchor, "ednet-kt4", "EdNet KT4", source="ednet", verbose=True)
active.set_active("ednet-kt4")
print(f"done in {time.time() - t0:.0f} s")
