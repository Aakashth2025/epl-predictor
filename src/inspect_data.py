"""Read-only inspection of the raw season files. Changes nothing."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

CORE = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
STATS = ["HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]


def load(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    return df.dropna(how="all")  # ignore fully blank rows


def main() -> None:
    files = sorted(RAW_DIR.glob("E0_*.csv"))
    if not files:
        raise SystemExit("No CSVs found. Run src/download_data.py first.")

    frames, column_sets = [], []
    print("=== Per season ===")
    for path in files:
        df = load(path)
        season = path.stem.split("_")[1]
        missing = [c for c in CORE + STATS if c not in df.columns]
        dates = pd.to_datetime(df.get("Date"), dayfirst=True,
                               format="mixed", errors="coerce")
        teams = pd.concat([df["HomeTeam"], df["AwayTeam"]]).nunique()
        print(f"{season}: rows={len(df)} cols={df.shape[1]} teams={teams} "
              f"dates={dates.min():%Y-%m-%d}..{dates.max():%Y-%m-%d} "
              f"bad_dates={dates.isna().sum()} missing_cols={missing}")
        column_sets.append(set(df.columns))
        keep = [c for c in CORE + STATS if c in df.columns]
        frames.append(df[keep].assign(Season=season, ParsedDate=dates))

    data = pd.concat(frames, ignore_index=True)

    print("\n=== Combined ===")
    print("shape:", data.shape)
    print("columns common to every season:", len(set.intersection(*column_sets)))
    print("\nmissing values:\n", data.isna().sum().to_string())
    print("\ndtypes:\n", data.dtypes.to_string())

    print("\n=== Sanity checks ===")
    dupes = data.duplicated(["Season", "HomeTeam", "AwayTeam"]).sum()
    print("duplicate fixtures:", dupes)
    expected = np.select([data.FTHG > data.FTAG, data.FTHG < data.FTAG],
                         ["H", "A"], default="D")
    print("FTR disagrees with score:", (expected != data.FTR).sum())
    if {"HS", "HST", "AS", "AST"} <= set(data.columns):
        bad = ((data.HST > data.HS) | (data.AST > data["AS"])).sum()
        print("shots on target > shots:", bad)

    print("\nresult share:\n", data.FTR.value_counts(normalize=True).round(3).to_string())
    print("\ngoal means:\n", data[["FTHG", "FTAG"]].mean().round(3).to_string())
    names = sorted(set(data.HomeTeam.dropna()) | set(data.AwayTeam.dropna()))
    print(f"\nteam names ({len(names)}):", names)
    print("\nfirst 3 rows:\n", data.head(3).T.to_string())


if __name__ == "__main__":
    main()
