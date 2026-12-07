"""Find matches where shots on target exceed total shots."""
from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

for path in sorted(RAW_DIR.glob("E0_*.csv")):
    df = pd.read_csv(path, encoding="utf-8-sig")
    bad = df[(df["HST"] > df["HS"]) | (df["AST"] > df["AS"])]
    if not bad.empty:
        print(path.name)
        print(bad[["Date", "HomeTeam", "AwayTeam", "HS", "HST", "AS", "AST"]].to_string(index=False))