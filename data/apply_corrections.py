#!/usr/bin/env python3
"""Apply the hand-made label corrections to the original train.csv.

  python data/apply_corrections.py path/to/train.csv train_corrected.csv
"""
import sys
from pathlib import Path

import pandas as pd

ids = set()
for f in sorted((Path(__file__).parent / "corrections").glob("flipped_*.txt")):
    ids |= {int(line) for line in f.read_text().split()}

df = pd.read_csv(sys.argv[1])
mask = df["id"].isin(ids)
df.loc[mask, "glasses"] = 1 - df.loc[mask, "glasses"]
df.to_csv(sys.argv[2], index=False)
print(f"Flipped {mask.sum()} of {len(df)} labels")
