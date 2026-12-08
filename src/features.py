"""Add rolling pre-match form features."""
from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
WINDOW = 5
STATS = ["Points", "GF", "GA", "SOTF", "SOTA"]
NAMES = ["MatchID", "Season", "Team", "GF", "GA", "SOTF", "SOTA"]


def team_view(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, in date order."""
    m = matches.rename_axis("MatchID").reset_index()
    home = m[["MatchID", "Season", "HomeTeam", "FTHG", "FTAG", "HST", "AST"]]
    away = m[["MatchID", "Season", "AwayTeam", "FTAG", "FTHG", "AST", "HST"]]
    long = pd.concat([home.set_axis(NAMES, axis=1).assign(Venue="Home"),
                      away.set_axis(NAMES, axis=1).assign(Venue="Away")])
    long = long.sort_values("MatchID").reset_index(drop=True)
    long["Points"] = np.select([long.GF > long.GA, long.GF == long.GA], [3, 1], 0)

    # Start a fresh history when a team returns after a season or more away
    year = long["Season"].str[:2].astype(int)
    gap = year.groupby(long["Team"]).diff() > 1
    long["Stint"] = gap.astype(int).groupby(long["Team"]).cumsum()
    return long


def prior_mean(long: pd.DataFrame, keys: list, suffix: str) -> pd.DataFrame:
    """Mean of the previous WINDOW matches, excluding the current one."""
    rolled = long.groupby(keys)[STATS].transform(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
    return rolled.add_suffix(suffix)


def add_features(matches: pd.DataFrame) -> pd.DataFrame:
    long = team_view(matches)
    feats = pd.concat([prior_mean(long, ["Team", "Stint"], "_L5"),
                       prior_mean(long, ["Team", "Stint", "Venue"], "_Venue5")],
                      axis=1)
    long = pd.concat([long, feats], axis=1)

    out = matches.copy()
    for venue in ["Home", "Away"]:
        part = long[long["Venue"] == venue].set_index("MatchID")[feats.columns]
        out = out.join(part.add_prefix(f"{venue}_"))
    return out


def check_no_leakage(matches: pd.DataFrame, cut: int) -> None:
    """Changing scores from row `cut` onward must not alter features up to `cut`."""
    fake = matches.copy()
    fake.loc[cut:, ["FTHG", "FTAG", "HST", "AST"]] += [7, 0, 5, 0]
    new = [c for c in add_features(matches).columns if c not in matches.columns]
    real, changed = add_features(matches)[new], add_features(fake)[new]
    assert real.iloc[: cut + 1].equals(changed.iloc[: cut + 1]), "leakage!"
    assert not real.equals(changed), "test changed nothing"


def main() -> None:
    matches = pd.read_csv(PROCESSED / "matches_elo.csv", dtype={"Season": str},
                          parse_dates=["Date"])
    out = add_features(matches)
    check_no_leakage(matches, cut=len(matches) // 2)
    out.to_csv(PROCESSED / "features.csv", index=False)

    new = [c for c in out.columns if c not in matches.columns]
    print("leakage check: passed")
    print("shape:", out.shape, "| new features:", len(new))
    print("rows with any missing feature:", int(out[new].isna().any(axis=1).sum()))
    print("\nlast match:")
    print(out.iloc[-1][["Date", "HomeTeam", "AwayTeam"] + new[:5]].to_string())


if __name__ == "__main__":
    main()