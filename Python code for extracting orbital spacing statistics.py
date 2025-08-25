import pandas as pd
import numpy as np
from pathlib import Path


CSV = "PS_2025.05.20_04.15.33.csv"
MIN_PLANETS = 5
USE_DEFAULT_FLAG = True
OUT_SUMMARY = "real_systems_summary_ge5.csv"
OUT_GAPS = "pooled_delta_a_ge5.csv"
OUT_A1 = "pooled_a_min_ge5.csv"


df = pd.read_csv(CSV, comment="#")

def pick(*cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

HOST  = pick("hostname", "pl_hostname")
PNAME = pick("pl_name", "planet_name")
A_COL = pick("semi_major_axis", "pl_orbsmax", "a")

if HOST is None or PNAME is None:
    raise KeyError(" Missing host or planet name column ( hostname / pl_hostname ,pl_name / planet_name )")

use_cols = [HOST, PNAME]
if A_COL: use_cols.append(A_COL)
if "default_flag" in df.columns: use_cols.append("default_flag")
df = df[use_cols].copy()

if USE_DEFAULT_FLAG and "default_flag" in df.columns:
    df = df[df["default_flag"] == 1].copy()


if A_COL:
    df[A_COL] = pd.to_numeric(df[A_COL], errors="coerce")


if A_COL:
    dfp = df.dropna(subset=[A_COL]).groupby([HOST, PNAME], as_index=False).agg({A_COL: "mean"})
else:
    raise KeyError ("No semi - major axis column found ( semi_major_axis /pl_orbsmax / a), cannot compute a .")



cnt = dfp.groupby(HOST)[PNAME].nunique()
hosts_ge5 = cnt[cnt >= MIN_PLANETS].index

rows = []
pooled_gaps = []
pooled_a1 = []

for host, grp in dfp.groupby(HOST):
    if host not in hosts_ge5:
        continue
    a_vals = np.sort(grp[A_COL].astype(float).values)
    a_vals = a_vals[np.isfinite(a_vals)]
    if len(a_vals) < MIN_PLANETS:
        continue

    gaps = np.diff(a_vals)
    gaps = gaps[gaps > 0]

    a_min = float(a_vals[0])
    a_max = float(a_vals[-1])
    span  = a_max - a_min

    if gaps.size > 0:
        mean_gap = float(np.mean(gaps))
        med_gap  = float(np.median(gaps))
        p25_gap  = float(np.percentile(gaps, 25))
        p75_gap  = float(np.percentile(gaps, 75))
        std_gap  = float(np.std(gaps, ddof=1)) if gaps.size > 1 else 0.0
        cv_gap   = float(std_gap / mean_gap) if mean_gap > 0 else np.nan
    else:
        mean_gap = med_gap = p25_gap = p75_gap = std_gap = cv_gap = np.nan


    periods = 365.25 * (a_vals ** 1.5)
    mean_P  = float(np.mean(periods))
    med_P   = float(np.median(periods))

    rows.append({
        "host": host,
        "N": int(len(a_vals)),
        "a_min_AU": a_min,
        "a_max_AU": a_max,
        "span_AU": span,
        "gap_mean_AU": mean_gap,
        "gap_median_AU": med_gap,
        "gap_p25_AU": p25_gap,
        "gap_p75_AU": p75_gap,
        "gap_cv": cv_gap,
        "P_mean_days": mean_P,
        "P_median_days": med_P,
    })

    if gaps.size:
        pooled_gaps.extend(gaps.tolist())
    pooled_a1.append(a_min)

summary = pd.DataFrame(rows).sort_values(["N","span_AU","gap_median_AU"], ascending=[False, True, True])
pd.DataFrame({"delta_a_AU": pooled_gaps}).to_csv(OUT_GAPS, index=False)
pd.DataFrame({"a_min_AU": pooled_a1}).to_csv(OUT_A1, index=False)
summary.to_csv(OUT_SUMMARY, index=False)

print ( f" Number of systems with N >= { MIN_PLANETS }: { summary . shape [0]} ")

print ( f" Collected a samples : {len( pooled_gaps )}; a_min samples :{ len( pooled_a1)}")

print ( f" Saved files :\n - { Path ( OUT_SUMMARY ). resolve () }\n - { Path ( OUT_GAPS ).resolve () }\n - { Path ( OUT_A1 ). resolve ()}")



print ("\n=== Summary of real systems ( first 10 rows ) ===")

print(summary.head(10).to_string(index=False))
