"""Descriptive check: how predictable was each season? Fits nothing."""
import pandas as pd

from features import PROCESSED

HOME_ADV = 60  # same home advantage used in the Elo ratings

d = pd.read_csv(PROCESSED / "model_data.csv", dtype={"Season": str})
d["EloPick"] = (d["EloDiff"] + HOME_ADV > 0).map({True: "H", False: "A"})
d["EloPickRight"] = d["EloPick"] == d["FTR"]
d["Upset"] = (d["FTR"] != "D") & ~d["EloPickRight"]

out = pd.DataFrame({
    "matches": d.groupby("Season").size(),
    "home%": d.groupby("Season")["FTR"].apply(lambda s: (s == "H").mean()),
    "draw%": d.groupby("Season")["FTR"].apply(lambda s: (s == "D").mean()),
    "away%": d.groupby("Season")["FTR"].apply(lambda s: (s == "A").mean()),
    "Elo pick accuracy": d.groupby("Season")["EloPickRight"].mean(),
    "upset%": d.groupby("Season")["Upset"].mean(),
})
print(out.round(3).to_string())