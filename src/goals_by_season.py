import pandas as pd

d = pd.read_csv("data/processed/model_data.csv", dtype={"Season": str})
d["Total"] = d["FTHG"] + d["FTAG"]
d["Over25"] = d["Total"] >= 3
d["BTTS"] = (d["FTHG"] > 0) & (d["FTAG"] > 0)
print(d.groupby("Season")[["Total", "Over25", "BTTS"]].mean().round(3))