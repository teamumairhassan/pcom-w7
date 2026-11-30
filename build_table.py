"""Collapse the per-version training data into one row per package (targets are identical for all
versions of a package) and compute the model features. Writes data/package_table.csv."""
import os, warnings
import pandas as pd
warnings.filterwarnings("ignore")
from features import build_features, TARGETS

HERE = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(HERE, "data", "merged_dataset.csv")
d = pd.read_csv(src, low_memory=False)
d["name"] = d.purl.str.replace(r"@[^@/]*$", "", regex=True)
rows = []
for name, g in d.groupby("name"):
    f = build_features(g.drop(columns=TARGETS + ["purl", "name"]))
    f.insert(0, "name", name)
    for t in TARGETS:
        f[t] = g[t].iloc[0]
    rows.append(f)
t = pd.concat(rows, ignore_index=True)
t.to_csv(os.path.join(HERE, "data", "package_table.csv"), index=False)
print(t.shape)
print((t[TARGETS] > 0).sum())
