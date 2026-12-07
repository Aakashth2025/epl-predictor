"""Merge the raw season files into one clean, date-ordered table."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATS = ["HS", "AS", "HST", "AST", "HC", "AC", "HY", "AY", "HR", "AR"]
COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"] + STATS


def load_season(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig").dropna(how="all")
    df = df[COLS].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df.insert(0, "Season", path.stem.split("_")[1])
    return df


def main() -> None:
    files = sorted((ROOT / "data" / "raw").glob("E0_*.csv"))
    data = pd.concat([load_season(f) for f in files], ignore_index=True)

    # Blank out impossible shot figures (float allows missing values)
    data[STATS] = data[STATS].astype("float64")
    for shots, target in [("HS", "HST"), ("AS", "AST")]:
        data.loc[data[target] > data[shots], [shots, target]] = float("nan")

    data = data.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

    # Validation: stop here if anything is wrong
    assert data["Date"].is_monotonic_increasing
    assert not data.duplicated(["Season", "HomeTeam", "AwayTeam"]).any()
    sizes = data.groupby("Season").size()
    assert (sizes.drop("2627") == 380).all(), sizes

    out = ROOT / "data" / "processed" / "matches.csv"
    data.to_csv(out, index=False)
    print("matches:", len(data))
    print("range:", data["Date"].min().date(), "to", data["Date"].max().date())
    print("missing cells:", int(data.isna().sum().sum()))


if __name__ == "__main__":
    main()