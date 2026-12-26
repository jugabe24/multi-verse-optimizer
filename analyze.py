"""Summarise the raw logs into results.csv, a table of wins and mean ranks.

Usage: python analyze.py [folder with results_* directories]
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ALGORITHMS = {"mvo": "Baseline", "mvo_memetic": "Memetic", "mvo_restart": "Restart"}
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

frames = []
for folder, name in ALGORITHMS.items():
    logs = pd.concat(pd.read_csv(f) for f in sorted((root / f"results_{folder}").glob("results_*.txt")))
    final = logs[logs["milestone"] == 100]
    frames.append(final.groupby(["dim", "funcid"])["error"].agg(["mean", "std", "count"]).assign(algorithm=name))

data = pd.concat(frames).reset_index()
assert (data["count"] == 10).all(), "every function needs 10 independent runs"
data[["algorithm", "dim", "funcid", "mean", "std"]].to_csv("results.csv", index=False)

for dim, group in data.groupby("dim"):
    table = group.pivot(index="funcid", columns="algorithm", values="mean")
    ranks = table.rank(axis=1)
    print(f"\nD = {dim} ({len(table)} functions)")
    print("  mean rank:", ranks.mean().round(3).to_dict())
    print(f"  Friedman p = {friedmanchisquare(*[table[c] for c in table]).pvalue:.4f}")
    for name in ("Memetic", "Restart"):
        better, worse = (table[name] < table["Baseline"]).sum(), (table[name] > table["Baseline"]).sum()
        p = wilcoxon(table[name], table["Baseline"]).pvalue
        print(f"  {name} vs Baseline: {better} better, {worse} worse, Wilcoxon p = {p:.4f}")
