"""Add head-to-head and attack/defence strength features."""
import pandas as pd
from features import PROCESSED, team_view

H2H_WINDOW, STRENGTH_WINDOW = 5, 10


def add_h2h(matches: pd.DataFrame) -> pd.DataFrame:
    """Previous meetings of the two teams, seen from today's home team."""
    first_home = matches["HomeTeam"] < matches["AwayTeam"]
    sign = first_home.map({True: 1, False: -1})
    pair = pd.Series([tuple(sorted(p)) for p in
                      zip(matches["HomeTeam"], matches["AwayTeam"])],
                     index=matches.index)
    # goal difference from the alphabetically first team's side
    gd = (matches["FTHG"] - matches["FTAG"]) * sign

    def prior(values):
        return values.groupby(pair).transform(
            lambda s: s.shift(1).rolling(H2H_WINDOW, min_periods=1).mean())

    first_wins = prior((gd > 0).astype(float))
    first_losses = prior((gd < 0).astype(float))

    out = matches.copy()
    out["H2H_Count"] = gd.groupby(pair).cumcount().clip(upper=H2H_WINDOW)
    out["H2H_GD"] = prior(gd) * sign
    out["H2H_HomeWinRate"] = first_wins.where(first_home, first_losses)
    return out


def add_strength(matches: pd.DataFrame) -> pd.DataFrame:
    """Team scoring/conceding relative to the league average so far."""
    # League goals per team per match, using earlier DATES only
    daily = matches.groupby("Date")[["FTHG", "FTAG"]].sum().sum(axis=1)
    team_games = matches.groupby("Date").size() * 2
    league = (daily.cumsum() / team_games.cumsum()).shift(1)

    long = team_view(matches)
    rolled = long.groupby(["Team", "Stint"])[["GF", "GA"]].transform(
        lambda s: s.shift(1).rolling(STRENGTH_WINDOW, min_periods=1).mean())
    average = long["MatchID"].map(matches["Date"]).map(league)
    long["Attack"] = rolled["GF"] / average
    long["Defence"] = rolled["GA"] / average  # higher means weaker

    out = matches.copy()
    for venue in ["Home", "Away"]:
        part = long[long["Venue"] == venue].set_index("MatchID")[["Attack", "Defence"]]
        out = out.join(part.add_prefix(f"{venue}_"))
    return out


def build(matches: pd.DataFrame) -> pd.DataFrame:
    return add_strength(add_h2h(matches))


def check_no_leakage(matches: pd.DataFrame, cut: int) -> None:
    fake = matches.copy()
    fake.loc[cut:, ["FTHG", "FTAG"]] += [7, 0]
    new = [c for c in build(matches).columns if c not in matches.columns]
    real, changed = build(matches)[new], build(fake)[new]
    assert real.iloc[: cut + 1].equals(changed.iloc[: cut + 1]), "leakage!"
    assert not real.equals(changed), "test changed nothing"


def main() -> None:
    matches = pd.read_csv(PROCESSED / "features.csv", dtype={"Season": str},
                          parse_dates=["Date"])
    out = build(matches)
    check_no_leakage(matches, cut=len(matches) // 2)
    out.to_csv(PROCESSED / "model_data.csv", index=False)

    new = [c for c in out.columns if c not in matches.columns]
    print("leakage check: passed")
    print("shape:", out.shape, "| new features:", len(new))
    print("matches with no head-to-head:", int((out["H2H_Count"] == 0).sum()))
    print("\nlast match:")
    print(out.iloc[-1][["HomeTeam", "AwayTeam"] + new].to_string())


if __name__ == "__main__":
    main()