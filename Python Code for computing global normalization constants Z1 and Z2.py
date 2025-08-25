import pandas as pd, numpy as np

CSV = "PS_2025.05.20_04.15.33.csv"
MIN_PLANETS = 5
USE_DEFAULT_FLAG = True

df = pd.read_csv(CSV, comment="#")

def pick(*cands):
    for c in cands:
        if c in df.columns: return c
    raise KeyError(cands)

HOST = pick("hostname", "pl_hostname")
PNAME = pick("pl_name", "planet_name")
R = pick("pl_rade", "R_earth", "radius")
M = pick("pl_bmasse", "pl_masse", "M_earth")

cols = [HOST, PNAME, R, M] + (["default_flag"] if "default_flag" in df.columns else [])
df = df[cols].copy()
if USE_DEFAULT_FLAG and "default_flag" in df.columns:
    df = df[df["default_flag"] == 1].copy()

df[R] = pd.to_numeric(df[R], errors="coerce")
df[M] = pd.to_numeric(df[M], errors="coerce")
df = df.dropna(subset=[HOST, PNAME])


df_planet = df.groupby([HOST, PNAME], as_index=False).agg({
    R: "mean",
    M: "mean",
})


cnt_all = df_planet.groupby(HOST)[PNAME].nunique()
hosts_ge5_all = cnt_all[cnt_all >= MIN_PLANETS].index


sub = df_planet[df_planet[HOST].isin(hosts_ge5_all)].copy()
sub = sub.dropna(subset=[R, M])


sub = sub[
    sub[R].between(0.3, 5.0) &
    sub[M].between(0.05, 100.0)
].copy()


sub["M_over_R"] = sub[M] / sub[R]



cnt_clean = sub.groupby(HOST)[PNAME].nunique()
hosts_ge5_clean = cnt_clean[cnt_clean >= MIN_PLANETS].index
sub = sub[sub[HOST].isin(hosts_ge5_clean)].copy()

print(f"Systems used (>=5 after cleaning): {sub[HOST].nunique()}  |  Planets used: {len(sub)}")


Z1 = float((sub[R]**2).mean())
Z2 = float((sub['M_over_R']).mean())    

print(f"Z1_GLOBAL = {Z1:.6f}")
print(f"Z2_GLOBAL = {Z2:.6f}")


