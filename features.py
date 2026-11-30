"""Package-level feature builder for the PCOM npm vulnerability task.

Input  : DataFrame with the version records of ONE package (PCOM record schema;
         the purl and target columns are not needed).
Output : one-row DataFrame of numeric features.

Time-series columns use M0 = OLDEST month ... M11 = NEWEST month (see the data
collection README). For the competition window this is M0 = 2025-07, M11 = 2026-06.
"""
import numpy as np
import pandas as pd

SEV = ["low", "moderate", "high", "critical", "unknown"]
# Output column headers (record schema "to be predicted" columns). Change here if the
# revised schema renames them.
TARGETS = [f"target_ghsa_{s}_count_90d" for s in SEV]

STATIC = ["unpacked_size", "file_count", "dependency_count", "optional_dependency_count",
          "peer_dependency_count", "dev_dependency_count", "bundled_dependency_count"]
FAMILIES = ["package_downloads", "package_download_days_observed", "package_stable_release_count",
            "issues_opened", "issues_closed", "issues_reopened", "pull_requests_opened",
            "pull_requests_closed_unmerged", "pull_requests_merged", "pull_requests_reopened",
            "issues_open_at_month_end", "pull_requests_open_at_month_end"] + \
           [f"ghsa_{s}_count" for s in SEV]
REF = pd.Timestamp("2026-07-01", tz="UTC")   # prediction date (end of M11 = 2026-06)


def _fam_cols(fam):
    return [f"{fam}_M{i}" for i in range(12)]


def build_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    # make the builder robust to missing / string columns
    numeric = STATIC + [c for fam in FAMILIES for c in _fam_cols(fam)] + \
              [f"ghsa_{s}_count" for s in SEV]
    for c in numeric:
        g[c] = pd.to_numeric(g[c], errors="coerce") if c in g.columns else np.nan
    for c in ("published_at", "package_created_at"):
        if c not in g.columns:
            g[c] = pd.NaT
    g["_pub"] = pd.to_datetime(g["published_at"], utc=True, errors="coerce")
    g["_cre"] = pd.to_datetime(g["package_created_at"], utc=True, errors="coerce")
    g = g.sort_values("_pub").reset_index(drop=True)
    last = g.iloc[-1]          # latest version = latest published_at (no purl in the input)
    f = {}
    n = len(g)
    f["n_versions"] = n
    f["log_n_versions"] = np.log1p(n)
    f["age_days"] = (last["_pub"] - last["_cre"]).days if pd.notna(last["_pub"]) and pd.notna(last["_cre"]) else np.nan
    f["days_since_last_pub"] = (REF - last["_pub"]).days if pd.notna(last["_pub"]) else np.nan
    span = max((g["_pub"].max() - g["_pub"].min()).days, 1) if n > 1 and g["_pub"].notna().any() else 1
    f["pub_span_days"] = span
    f["releases_per_30d"] = n / span * 30 if n > 1 else 0.0
    for w in (30, 90):
        f[f"n_rel_last{w}d"] = int(((last["_pub"] - g["_pub"]).dt.days <= w).sum()) if pd.notna(last["_pub"]) else 0
    gaps = g["_pub"].diff().dt.total_seconds().dropna() / 86400
    f["gap_mean"] = gaps.mean() if len(gaps) else np.nan
    f["gap_median"] = gaps.median() if len(gaps) else np.nan
    for c in STATIC:
        f[f"{c}_last"] = last[c]
        f[f"{c}_mean"] = g[c].mean()
        f[f"{c}_max"] = g[c].max()
        f[f"{c}_chg"] = last[c] - g[c].iloc[0]
    for fam in FAMILIES:
        v = g[_fam_cols(fam)].astype(float)
        lv = v.iloc[-1].values                       # 12-month series of the latest version, oldest -> newest
        f[f"{fam}_last_sum"] = np.nansum(lv)
        f[f"{fam}_last_recent3"] = np.nansum(lv[-3:])   # M9..M11 (newest)
        f[f"{fam}_last_old3"] = np.nansum(lv[:3])       # M0..M2 (oldest)
        f[f"{fam}_last_max"] = np.nanmax(lv) if np.isfinite(lv).any() else np.nan
        f[f"{fam}_trend"] = np.nansum(lv[-3:]) - np.nansum(lv[-6:-3])   # newest quarter minus previous quarter
        f[f"{fam}_allmax"] = np.nanmax(v.values) if np.isfinite(v.values).any() else np.nan
    for s in SEV:
        col = f"ghsa_{s}_count"
        f[f"{col}_last"] = last[col]
        f[f"{col}_max"] = g[col].max()
    f["ghsa_total_last"] = np.nansum([last[f"ghsa_{s}_count"] for s in SEV])
    f["ghsa_total_recent3"] = sum(f[f"ghsa_{s}_count_last_recent3"] for s in SEV)
    f["ghsa_total_last12"] = sum(f[f"ghsa_{s}_count_last_sum"] for s in SEV)
    f["dl_recent_ratio"] = f["package_downloads_last_recent3"] / (f["package_downloads_last_sum"] + 1)
    f["log_dl"] = np.log1p(f["package_downloads_last_sum"])
    return pd.DataFrame([f])
