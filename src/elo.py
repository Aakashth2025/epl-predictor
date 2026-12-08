"""Add pre-match Elo ratings to every match."""
from pathlib import Path
import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
START, K, HOME_ADV = 1500.0, 20, 60


def add_elo(matches: pd.DataFrame):
    ratings, previous, season = {}, set(), None
    home_pre, away_pre = [], []

    for row in matches.itertuples():
        if row.Season != season:  # a new season begins
            season = row.Season
            games = matches[matches["Season"] == season]
            teams = set(games["HomeTeam"]) | set(games["AwayTeam"])
            if not previous:
                ratings = {t: START for t in teams}
            else:
                relegated = previous - teams
                entry = sum(ratings[t] for t in relegated) / len(relegated)
                for t in teams - previous:  # promoted teams
                    ratings[t] = entry
            previous = teams

        home, away = ratings[row.HomeTeam], ratings[row.AwayTeam]
        home_pre.append(home)  # record BEFORE using the result
        away_pre.append(away)

        expected = 1 / (1 + 10 ** ((away - home - HOME_ADV) / 400))
        actual = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]
        change = K * (actual - expected)
        ratings[row.HomeTeam] = home + change
        ratings[row.AwayTeam] = away - change

    out = matches.assign(HomeElo=home_pre, AwayElo=away_pre)
    out["EloDiff"] = out["HomeElo"] - out["AwayElo"]
    return out, {t: ratings[t] for t in previous}


def check_no_leakage(matches: pd.DataFrame, cut: int) -> None:
    """Changing results from row `cut` onward must not alter ratings up to `cut`."""
    fake = matches.copy()
    fake.loc[cut:, "FTR"] = fake.loc[cut:, "FTR"].map({"H": "A", "A": "H", "D": "H"})
    cols = ["HomeElo", "AwayElo"]
    real_elo, fake_elo = add_elo(matches)[0][cols], add_elo(fake)[0][cols]
    assert real_elo.iloc[: cut + 1].equals(fake_elo.iloc[: cut + 1]), "leakage!"
    assert not real_elo.equals(fake_elo), "test changed nothing"


def main() -> None:
    matches = pd.read_csv(PROCESSED / "matches.csv", dtype={"Season": str},
                          parse_dates=["Date"])
    out, current = add_elo(matches)
    check_no_leakage(matches, cut=len(matches) // 2)
    out.to_csv(PROCESSED / "matches_elo.csv", index=False)

    table = pd.Series(current).sort_values(ascending=False).round(1)
    print("leakage check: passed")
    print("mean rating:", round(sum(current.values()) / len(current), 1))
    print("\ntop 5:\n" + table.head(5).to_string())
    print("\nbottom 5:\n" + table.tail(5).to_string())


if __name__ == "__main__":
    main()