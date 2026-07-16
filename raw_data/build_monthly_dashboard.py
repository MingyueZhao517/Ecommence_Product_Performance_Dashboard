from pathlib import Path
import json
import math
import re

import numpy as np
import pandas as pd

from cross_sell_review.build_cross_sell_review import clean_frame as clean_cross_sell_frame, make_payload as make_cross_sell_payload


ROOT = Path(__file__).resolve().parent
MONTHLY = ROOT / "Monthly_Data"
QUARTERLY = ROOT / "Quarterly_Data"
YEARLY = ROOT / "Yearly_Data"
DAYS_OF_SUPPLY = ROOT / "Days_of_supply"
MONTHLY_CLEANED = MONTHLY / "cleaned"
QUARTERLY_CLEANED = QUARTERLY / "cleaned"
YEARLY_CLEANED = YEARLY / "cleaned"
CROSS_SELL_PRODUCT = QUARTERLY / "2026.1-2026.6_crosssell.csv"
CROSS_SELL_CAMPAIGN = QUARTERLY / "2026.1-2026.6_crossell_campaign.csv"

MONTH_PATTERN = re.compile(r"^(?P<year>\d{4})_(?P<month>\d{2})(?:_(?P<kind>NTB|Halo))?\.csv$", re.I)
DATE_RANGE_PATTERN = re.compile(
    r"(?P<start_year>\d{4})[.-](?P<start_month>\d{1,2})[.-](?P<start_day>\d{1,2})-"
    r"(?P<end_year>\d{4})[.-](?P<end_month>\d{1,2})[.-](?P<end_day>\d{1,2})",
    re.I,
)

GROUP_CRITERIA = {
    "Scale winners": "High latest-month sales, positive month-over-month sales growth, and acceptable TACOS.",
    "Efficiency risk": "High ad spend with weak sales movement or rising TACOS.",
    "Acquisition engines": "Strong new-to-brand customer rate or new-to-brand sales contribution.",
    "Halo opportunity": "Meaningful halo sales or halo customer contribution.",
    "Watchlist": "Declining sales, low conversion, or missing latest-month activity.",
    "Stable / monitor": "No major risk or breakout signal; continue monitoring.",
}


def month_label(year, month):
    return f"{year}-{month}"


def month_display(month):
    dt = pd.to_datetime(f"{month}-01", errors="coerce")
    return month if pd.isna(dt) else dt.strftime("%b %Y")


def date_display(value):
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return str(value)
    return f"{dt.strftime('%b')} {dt.day}, {dt.year}"


def parse_date_range(path):
    match = DATE_RANGE_PATTERN.search(path.stem)
    if not match:
        return None
    start = pd.Timestamp(
        int(match.group("start_year")),
        int(match.group("start_month")),
        int(match.group("start_day")),
    )
    end = pd.Timestamp(
        int(match.group("end_year")),
        int(match.group("end_month")),
        int(match.group("end_day")),
    )
    return start, end


def select_latest_quarterly_file():
    candidates = []
    for path in sorted(QUARTERLY.glob("*.csv")):
        parsed = parse_date_range(path)
        if parsed:
            start, end = parsed
            candidates.append((end, start, path))
    if not candidates:
        return next(iter(sorted(QUARTERLY.glob("*.csv"))), None), None
    end, start, path = max(candidates, key=lambda item: (item[0], item[1], item[2].name))
    return path, {
        "source": path.name,
        "start": start.strftime("%Y-%m-%d"),
        "end": end.strftime("%Y-%m-%d"),
        "window": f"{start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}",
        "window_label": f"{date_display(start)} - {date_display(end)}",
    }

def select_latest_days_of_supply_file():
    candidates = sorted(DAYS_OF_SUPPLY.glob("*.csv"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime, path.name))


def load_days_of_supply():
    path = select_latest_days_of_supply_file()
    columns = ["asin", "total_days_supply_open_shipments", "afn_days_supply"]
    if path is None:
        empty = pd.DataFrame(columns=columns)
        empty.attrs["source_meta"] = {"source": None, "rows": 0, "unique_asins": 0, "blank_asins": 0}
        return empty

    raw = pd.read_csv(path)
    source_cols = {
        "ASIN": "asin",
        "Total Days of Supply (including units from open shipments)": "total_days_supply_open_shipments",
        "Days of Supply at Amazon Fulfillment Network": "afn_days_supply",
    }
    missing = [col for col in source_cols if col not in raw.columns]
    if missing:
        raise ValueError(f"Days of supply CSV is missing required columns: {', '.join(missing)}")

    dos = raw[list(source_cols)].rename(columns=source_cols).copy()
    asin = dos["asin"].astype("string").str.strip()
    blank_asins = int((asin.isna() | (asin == "") | (asin.str.lower() == "nan")).sum())
    dos = dos.loc[~(asin.isna() | (asin == "") | (asin.str.lower() == "nan"))].copy()
    dos["asin"] = dos["asin"].astype("string").str.strip()
    for col in ["total_days_supply_open_shipments", "afn_days_supply"]:
        dos[col] = pd.to_numeric(dos[col], errors="coerce")
    dos = dos.sort_values("asin").drop_duplicates("asin", keep="first")
    dos.attrs["source_meta"] = {
        "source": path.name,
        "rows": int(len(raw)),
        "unique_asins": int(dos["asin"].nunique(dropna=True)),
        "blank_asins": blank_asins,
    }
    return dos[columns]

def number(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    return value


def records(df):
    return [{key: number(value) for key, value in row.items()} for row in df.to_dict("records")]


def safe_div(num, den):
    return num / den.replace(0, np.nan)


def clean_asin_frame(df):
    if "asin" not in df.columns:
        raise ValueError("Expected an asin column")
    original_rows = len(df)
    asin = df["asin"].astype("string").str.strip()
    keep = asin.notna() & (asin != "") & (asin.str.lower() != "nan")
    cleaned = df.loc[keep].copy()
    cleaned["asin"] = cleaned["asin"].astype("string").str.strip()
    return cleaned, original_rows - len(cleaned)


def discover_monthly_files():
    discovered = []
    for path in sorted(MONTHLY.glob("*.csv")):
        match = MONTH_PATTERN.match(path.name)
        if not match:
            continue
        kind = (match.group("kind") or "base").lower()
        discovered.append(
            {
                "path": path,
                "filename": path.name,
                "month": month_label(match.group("year"), match.group("month")),
                "kind": "halo" if kind == "halo" else ("ntb" if kind == "ntb" else "base"),
            }
        )
    return discovered


def read_and_clean_monthly():
    MONTHLY_CLEANED.mkdir(parents=True, exist_ok=True)
    discovered = discover_monthly_files()
    if not discovered:
        raise ValueError("No monthly CSV files found")

    cleaned_frames = {}
    cleanup_rows = []
    for item in discovered:
        df = pd.read_csv(item["path"])
        cleaned, removed = clean_asin_frame(df)
        cleaned.to_csv(MONTHLY_CLEANED / item["filename"], index=False)
        cleaned_frames[(item["month"], item["kind"])] = cleaned
        cleanup_rows.append(
            {
                "file": item["filename"],
                "source_folder": "Monthly_Data",
                "month": item["month"],
                "dataset_type": item["kind"],
                "original_rows": int(len(df)),
                "removed_blank_asin_rows": int(removed),
                "remaining_rows": int(len(cleaned)),
                "unique_asins": int(cleaned["asin"].nunique(dropna=True)),
            }
        )

    cleanup_summary = pd.DataFrame(cleanup_rows)
    cleanup_summary.to_csv(MONTHLY_CLEANED / "cleanup_summary.csv", index=False)
    return cleaned_frames, cleanup_summary, cleanup_rows, sorted({item["month"] for item in discovered})


def clean_context_sources():
    QUARTERLY_CLEANED.mkdir(parents=True, exist_ok=True)
    YEARLY_CLEANED.mkdir(parents=True, exist_ok=True)

    quarterly_path, quarterly_meta = select_latest_quarterly_file()
    yearly_path = next(iter(sorted(YEARLY.glob("*.csv"))), None)
    if quarterly_path is None or yearly_path is None:
        raise ValueError("Quarterly and yearly CSV sources are required")
    if quarterly_meta is None:
        quarterly_meta = {
            "source": quarterly_path.name,
            "start": None,
            "end": None,
            "window": quarterly_path.stem,
            "window_label": quarterly_path.stem,
        }

    quarterly_raw = pd.read_csv(quarterly_path)
    yearly_raw = pd.read_csv(yearly_path)
    quarterly, quarterly_removed = clean_asin_frame(quarterly_raw)
    yearly, yearly_removed = clean_asin_frame(yearly_raw)

    quarterly = quarterly.sort_values("asin").drop_duplicates("asin", keep="first")
    yearly = yearly.sort_values("asin").drop_duplicates("asin", keep="first")
    quarterly.attrs["source_meta"] = quarterly_meta
    yearly.attrs["source_meta"] = {"source": yearly_path.name, "window": "2025-05 to 2026-04"}
    quarterly.to_csv(QUARTERLY_CLEANED / "quarterly_cleaned.csv", index=False)
    yearly.to_csv(YEARLY_CLEANED / "yearly_cleaned.csv", index=False)

    cleanup_rows = [
        {
            "file": quarterly_path.name,
            "source_folder": "Quarterly_Data",
            "month": quarterly_meta["window"],
            "dataset_type": "quarterly",
            "original_rows": int(len(quarterly_raw)),
            "removed_blank_asin_rows": int(quarterly_removed),
            "remaining_rows": int(len(quarterly)),
            "unique_asins": int(quarterly["asin"].nunique(dropna=True)),
        },
        {
            "file": yearly_path.name,
            "source_folder": "Yearly_Data",
            "month": "2025-05 to 2026-04",
            "dataset_type": "yearly",
            "original_rows": int(len(yearly_raw)),
            "removed_blank_asin_rows": int(yearly_removed),
            "remaining_rows": int(len(yearly)),
            "unique_asins": int(yearly["asin"].nunique(dropna=True)),
        },
    ]
    return quarterly, yearly, cleanup_rows


def coerce_numeric(df):
    for col in df.columns:
        if col in {"asin", "asin_name", "month", "source"}:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() or df[col].isna().all():
            df[col] = converted
    return df


def build_joined(cleaned_frames, months):
    ntb_zero_cols = [
        "total_customers",
        "ntb_customers",
        "ntb_customer_pct",
        "total_sales",
        "ntb_sales",
        "ntb_sales_pct",
        "total_units",
        "ntb_units",
        "ntb_units_pct",
        "dsp_impressions",
        "dsp_spend",
        "dsp_reached_customers",
        "dsp_ntb_customers",
        "dsp_ntb_customer_pct",
        "dsp_ntb_sales",
        "dsp_ntb_sales_pct",
    ]
    frames = []
    for month in months:
        if (month, "base") not in cleaned_frames:
            continue
        base = cleaned_frames[(month, "base")].copy()
        ntb = cleaned_frames.get((month, "ntb"), pd.DataFrame({"asin": []})).copy()
        halo = cleaned_frames.get((month, "halo"), pd.DataFrame({"asin": []})).copy()
        base["month"] = month

        ntb = ntb.sort_values("asin").drop_duplicates("asin", keep="first")
        halo = halo.sort_values("asin").drop_duplicates("asin", keep="first")

        ntb_cols = [
            "asin",
            "total_customers",
            "ntb_customers",
            "ntb_customer_pct",
            "total_sales",
            "ntb_sales",
            "ntb_sales_pct",
            "total_units",
            "ntb_units",
            "ntb_units_pct",
            "dsp_impressions",
            "dsp_spend",
            "dsp_reached_customers",
            "dsp_ntb_customers",
            "dsp_ntb_customer_pct",
            "dsp_ntb_sales",
            "dsp_ntb_sales_pct",
        ]
        halo_cols = [
            "asin",
            "halo_customers",
            "halo_sales",
            "halo_units",
            "halo_purchases",
            "halo_asin_count",
            "dsp_exposed_customers",
            "dsp_impression_events",
            "dsp_clicks",
            "dsp_campaign_count",
            "halo_sales_per_customer",
            "halo_units_per_customer",
            "halo_sales_per_dsp_exposed_customer",
            "halo_roas",
        ]

        joined = base.merge(ntb[[c for c in ntb_cols if c in ntb.columns]], on="asin", how="left")
        joined = joined.merge(halo[[c for c in halo_cols if c in halo.columns]], on="asin", how="left")
        frames.append(joined)

    joined = pd.concat(frames, ignore_index=True)
    joined = coerce_numeric(joined)
    for col in ntb_zero_cols:
        if col not in joined.columns:
            joined[col] = 0
        else:
            joined[col] = joined[col].fillna(0)
    joined["organic_sales_share"] = safe_div(joined["organic_sales"], joined["total_retail_sales"])
    joined["ad_attributed_sales_share"] = safe_div(joined["ad_attributed_sales"], joined["total_retail_sales"])
    joined["sales_per_unique_customer"] = safe_div(joined["total_retail_sales"], joined["unique_customers"])
    joined["ntb_sales_per_ntb_customer"] = safe_div(joined["ntb_sales"], joined["ntb_customers"])
    joined["click_through_proxy"] = safe_div(joined["allocated_clicks"], joined["allocated_impressions"])
    joined["cost_per_click"] = safe_div(joined["total_ad_spend"], joined["allocated_clicks"])
    joined["cost_per_ad_attributed_purchase"] = safe_div(joined["total_ad_spend"], joined["ad_attributed_purchases"])
    joined.to_csv(MONTHLY_CLEANED / "asin_monthly_joined.csv", index=False)
    return joined


def month_summary(joined):
    rows = []
    for month, df in joined.groupby("month", sort=True):
        sales = df["total_retail_sales"].sum(skipna=True)
        spend = df["total_ad_spend"].sum(skipna=True)
        rows.append(
            {
                "month": month,
                "month_display": month_display(month),
                "asins": int(df["asin"].nunique()),
                "total_sales": float(sales),
                "ad_spend": float(spend),
                "ad_sales": float(df["ad_attributed_sales"].sum(skipna=True)),
                "organic_sales": float(df["organic_sales"].sum(skipna=True)),
                "unique_customers": float(df["unique_customers"].sum(skipna=True)),
                "ntb_customers": float(df["ntb_customers"].sum(skipna=True)),
                "ntb_sales": float(df["ntb_sales"].sum(skipna=True)),
                "halo_sales": float(df["halo_sales"].sum(skipna=True)),
                "tacos": float(spend / sales) if sales else None,
            }
        )
    return rows


def ytd_summary(joined):
    sales = joined["total_retail_sales"].sum(skipna=True)
    spend = joined["total_ad_spend"].sum(skipna=True)
    return {
        "total_sales": float(sales),
        "ad_spend": float(spend),
        "tacos": float(spend / sales) if sales else None,
        "ad_sales": float(joined["ad_attributed_sales"].sum(skipna=True)),
        "organic_sales": float(joined["organic_sales"].sum(skipna=True)),
        "ntb_customers": float(joined["ntb_customers"].sum(skipna=True)),
        "ntb_sales": float(joined["ntb_sales"].sum(skipna=True)),
        "active_months": int(joined["month"].nunique()),
    }


def build_summary(joined, months):
    values = [
        "total_retail_sales",
        "total_ad_spend",
        "tacos",
        "ad_attributed_sales",
        "organic_sales",
        "unique_customers",
        "conversion_rate",
        "ntb_customers",
        "ntb_customer_pct",
        "ntb_sales",
        "halo_customers",
        "halo_sales",
        "organic_sales_share",
        "ad_attributed_sales_share",
        "sales_per_unique_customer",
        "click_through_proxy",
        "cost_per_click",
        "cost_per_ad_attributed_purchase",
    ]
    wide = joined.pivot_table(index=["asin", "asin_name"], columns="month", values=values, aggfunc="first")
    wide.columns = [f"{metric}_{month}" for metric, month in wide.columns]
    wide = wide.reset_index()

    ytd_sum_metrics = [
        "total_retail_sales",
        "total_ad_spend",
        "ad_attributed_sales",
        "organic_sales",
        "unique_customers",
        "ntb_customers",
        "ntb_sales",
        "halo_sales",
    ]
    for metric in ytd_sum_metrics:
        metric_cols = [f"{metric}_{m}" for m in months if f"{metric}_{m}" in wide.columns]
        wide[f"ytd_{metric}"] = wide[metric_cols].fillna(0).sum(axis=1) if metric_cols else 0
    wide["ytd_tacos"] = safe_div(wide["ytd_total_ad_spend"], wide["ytd_total_retail_sales"])
    active_cols = [f"total_retail_sales_{m}" for m in months if f"total_retail_sales_{m}" in wide.columns]
    wide["active_month_count"] = wide[active_cols].notna().sum(axis=1) if active_cols else 0

    latest = months[-1]
    previous = months[-2] if len(months) > 1 else None
    for metric in ["total_retail_sales", "total_ad_spend", "tacos", "unique_customers"]:
        latest_col = f"{metric}_{latest}"
        previous_col = f"{metric}_{previous}" if previous else None
        if previous_col and previous_col in wide.columns:
            wide[f"{metric}_mom_change"] = wide[latest_col].fillna(0) - wide[previous_col].fillna(0)
            wide[f"{metric}_mom_pct_change"] = np.where(
                wide[previous_col].replace(0, np.nan).notna(),
                (wide[latest_col].fillna(0) - wide[previous_col].fillna(0)) / wide[previous_col].replace(0, np.nan),
                np.nan,
            )
        else:
            wide[f"{metric}_mom_change"] = np.nan
            wide[f"{metric}_mom_pct_change"] = np.nan

    latest_sales = wide[f"total_retail_sales_{latest}"].fillna(0)
    previous_sales = wide[f"total_retail_sales_{previous}"].fillna(0) if previous else pd.Series(0, index=wide.index)
    sales_75 = latest_sales.quantile(0.75)
    spend_75 = wide[f"total_ad_spend_{latest}"].fillna(0).quantile(0.75)
    ntb_75 = wide[f"ntb_customer_pct_{latest}"].dropna().quantile(0.75)
    halo_75 = wide[f"halo_sales_{latest}"].fillna(0).quantile(0.75)
    ntb_sales_75 = wide[f"ntb_sales_{latest}"].fillna(0).quantile(0.75)
    conv_25 = joined["conversion_rate"].dropna().quantile(0.25)

    groups = []
    reasons = []
    for idx, row in wide.iterrows():
        sales_latest = row.get(f"total_retail_sales_{latest}", 0) or 0
        sales_change = row.get("total_retail_sales_mom_change", 0) or 0
        spend_latest = row.get(f"total_ad_spend_{latest}", 0) or 0
        tacos_latest = row.get(f"tacos_{latest}", np.nan)
        tacos_previous = row.get(f"tacos_{previous}", np.nan) if previous else np.nan
        ntb_pct = row.get(f"ntb_customer_pct_{latest}", np.nan)
        ntb_sales = row.get(f"ntb_sales_{latest}", 0) or 0
        halo_sales = row.get(f"halo_sales_{latest}", 0) or 0
        conv = row.get(f"conversion_rate_{latest}", np.nan)

        reason = []
        if sales_latest >= sales_75 and sales_change > 0 and (pd.isna(tacos_latest) or tacos_latest <= 0.12):
            group = "Scale winners"
            reason.append(GROUP_CRITERIA[group])
        elif spend_latest >= spend_75 and (sales_change <= 0 or (not pd.isna(tacos_latest) and not pd.isna(tacos_previous) and tacos_latest > tacos_previous)):
            group = "Efficiency risk"
            reason.append(GROUP_CRITERIA[group])
        elif (not pd.isna(ntb_pct) and ntb_pct >= ntb_75) or ntb_sales >= ntb_sales_75:
            group = "Acquisition engines"
            reason.append(GROUP_CRITERIA[group])
        elif halo_sales > 0 and halo_sales >= halo_75:
            group = "Halo opportunity"
            reason.append(GROUP_CRITERIA[group])
        elif sales_change < 0 or (not pd.isna(conv) and conv < conv_25):
            group = "Watchlist"
            reason.append(GROUP_CRITERIA[group])
        else:
            group = "Stable / monitor"
            reason.append(GROUP_CRITERIA[group])

        if previous and previous_sales.iloc[idx] == 0 and sales_latest > 0:
            reason.append(f"Present in {month_display(latest)} but not {month_display(previous)} base file.")
        if previous and previous_sales.iloc[idx] > 0 and sales_latest == 0:
            reason.append(f"Present in {month_display(previous)} but not {month_display(latest)} base file.")
        groups.append(group)
        reasons.append(" ".join(reason))

    wide["action_group"] = groups
    wide["action_reason"] = reasons
    wide["group_criteria"] = wide["action_group"].map(GROUP_CRITERIA)
    wide["short_name"] = wide["asin_name"].fillna("").str.slice(0, 92)
    wide = wide.sort_values(f"total_retail_sales_{latest}", ascending=False, na_position="last")
    wide.to_csv(MONTHLY_CLEANED / "asin_mom_summary.csv", index=False)
    return wide

def add_days_of_supply(wide, days_supply):
    supply_cols = ["total_days_supply_open_shipments", "afn_days_supply"]
    wide = wide.drop(columns=[col for col in supply_cols if col in wide.columns], errors="ignore")
    if days_supply.empty:
        for col in supply_cols:
            wide[col] = np.nan
        wide.to_csv(MONTHLY_CLEANED / "asin_mom_summary.csv", index=False)
        return wide

    merged = wide.merge(days_supply, on="asin", how="left")
    merged.to_csv(MONTHLY_CLEANED / "asin_mom_summary.csv", index=False)
    return merged

def enrich_health(wide, quarterly, yearly, latest_month):
    quarterly_cols = [
        "asin",
        "sns_sales_growth_rate",
        "new_sns_subscriber_growth_rate",
        "sns_repeat_order_customer_rate_change",
        "first_90d_repeat_buyer_rate",
        "last_90d_repeat_buyer_rate",
        "repeat_buyer_rate_change",
    ]
    yearly_cols = [
        "asin",
        "unique_customers",
        "repeat_customers_180d",
        "churned_180d_customers",
        "retention_rate_180d",
        "churn_rate_180d",
        "one_purchase_churn_rate",
        "avg_sales_per_unique_customer",
    ]

    monthly_keys = set(wide["asin"])
    q = quarterly[[c for c in quarterly_cols if c in quarterly.columns]].copy()
    y = yearly[[c for c in yearly_cols if c in yearly.columns]].copy()
    y["repeat_purchase_rate_180d"] = safe_div(y["repeat_customers_180d"], y["unique_customers"])
    full = wide.merge(q, on="asin", how="left").merge(y, on="asin", how="left")
    full["has_quarterly_context"] = full["sns_sales_growth_rate"].notna()
    full["has_yearly_context"] = full["churn_rate_180d"].notna()

    sales_col = f"total_retail_sales_{latest_month}"
    tacos_col = f"tacos_{latest_month}"
    ntb_col = f"ntb_customer_pct_{latest_month}"
    halo_col = f"halo_sales_{latest_month}"

    sales_score = full[sales_col].rank(pct=True).fillna(0) * 20
    growth_score = full["total_retail_sales_mom_change"].rank(pct=True).fillna(0) * 15
    efficiency_score = (1 - full[tacos_col].rank(pct=True)).fillna(0.5) * 15
    ntb_score = full[ntb_col].rank(pct=True).fillna(0) * 10
    halo_score = full[halo_col].rank(pct=True).fillna(0) * 10
    sns_score = full["sns_sales_growth_rate"].rank(pct=True).fillna(0) * 10
    retention_score = full["repeat_purchase_rate_180d"].rank(pct=True).fillna(0) * 10
    churn_score = (1 - full["churn_rate_180d"].rank(pct=True)).fillna(0.5) * 10
    full["health_score"] = (sales_score + growth_score + efficiency_score + ntb_score + halo_score + sns_score + retention_score + churn_score).round(1)

    def recommendation(row):
        if row["action_group"] == "Scale winners" and (pd.isna(row.get("churn_rate_180d")) or row.get("churn_rate_180d") <= 0.75):
            return "Scale budget"
        if row["action_group"] == "Efficiency risk":
            return "Improve ad efficiency"
        if row.get("churn_rate_180d", np.nan) > 0.85 or row.get("one_purchase_churn_rate", np.nan) > 0.8:
            return "Improve retention"
        if row["action_group"] == "Acquisition engines":
            return "Protect acquisition flow"
        if row["action_group"] == "Halo opportunity":
            return "Investigate cross-sell"
        if row[sales_col] == 0 or pd.isna(row[sales_col]):
            return "Investigate product activity"
        return "Monitor"

    def risk_segment(row):
        latest_sales = row.get(sales_col, 0) or 0
        ytd_sales = row.get("ytd_total_retail_sales", 0) or 0
        churn = row.get("churn_rate_180d", np.nan)
        repeat = row.get("repeat_purchase_rate_180d", np.nan)
        sales_anchor = max(latest_sales, ytd_sales)
        sales_cutoff = full["ytd_total_retail_sales"].fillna(0).quantile(0.75)
        if not pd.isna(churn) and sales_anchor >= sales_cutoff and churn >= 0.80:
            return "Urgent retention risk"
        if not pd.isna(churn) and sales_anchor >= sales_cutoff and churn < 0.80:
            return "Strong product"
        if not pd.isna(churn) and sales_anchor < sales_cutoff and churn >= 0.80:
            return "Low-priority fix"
        if not pd.isna(repeat) and repeat >= 0.30:
            return "Niche but healthy"
        return "Monitor"

    full["yearly_risk_segment"] = full.apply(risk_segment, axis=1)
    full["recommended_action"] = full.apply(recommendation, axis=1)

    q_keys = set(quarterly["asin"])
    y_keys = set(yearly["asin"])
    historical_keys = sorted((q_keys | y_keys) - monthly_keys)
    historical = pd.DataFrame({"asin": historical_keys})
    historical = historical.merge(quarterly[["asin", "asin_name"]].drop_duplicates("asin"), on="asin", how="left")
    historical = historical.merge(q, on="asin", how="left")
    historical = historical.merge(y, on="asin", how="left")
    historical["source_context"] = np.select(
        [historical["sns_sales_growth_rate"].notna() & historical["churn_rate_180d"].notna(), historical["sns_sales_growth_rate"].notna(), historical["churn_rate_180d"].notna()],
        ["Quarterly + Yearly", "Quarterly only", "Yearly only"],
        default="Historical",
    )

    full.to_csv(MONTHLY_CLEANED / "asin_full_health_summary.csv", index=False)
    historical.to_csv(MONTHLY_CLEANED / "historical_only_asins.csv", index=False)
    return full, historical


def cross_sell_analysis_payload():
    product = clean_cross_sell_frame(CROSS_SELL_PRODUCT)
    campaign = clean_cross_sell_frame(CROSS_SELL_CAMPAIGN, require_campaign=True)
    payload = make_cross_sell_payload(product, campaign)
    payload["source_product"] = CROSS_SELL_PRODUCT.name
    payload["source_campaign"] = CROSS_SELL_CAMPAIGN.name
    return payload


def quarterly_analysis_payload(quarterly):
    q = coerce_numeric(quarterly.copy())
    meta = quarterly.attrs.get("source_meta", {})
    q["short_name"] = q.get("asin_name", "").fillna("").astype(str).str.slice(0, 92)
    q["suggested_support"] = "Consider more support through ads, coupons, inventory planning, or placement."
    q["suggested_check"] = "Check ads, pricing, inventory, coupon status, and listing health."
    q["repeat_opportunity"] = "Strong repeat behavior. Consider more acquisition support."
    q["base_note"] = "High rate, but validate with more buyer volume before scaling."
    q["decline_score"] = q[["sns_sales_growth_rate", "new_sns_subscriber_growth_rate"]].clip(upper=0).sum(axis=1)
    q["first_90d_repeat_customers"] = q["first_90d_total_buyers"] * q["first_90d_repeat_buyer_rate"]
    q["last_90d_repeat_customers"] = q["last_90d_total_buyers"] * q["last_90d_repeat_buyer_rate"]

    sales = q.get("last_90d_sns_sales", pd.Series(dtype="float64"))
    subscriber_growth = q.get("new_sns_subscriber_growth_rate", pd.Series(dtype="float64"))
    sns_growth = q.get("sns_sales_growth_rate", pd.Series(dtype="float64"))
    buyers = q.get("last_90d_total_buyers", pd.Series(dtype="float64"))
    repeat_customers = q.get("last_90d_repeat_customers", pd.Series(dtype="float64"))
    repeat_rate = q.get("last_90d_repeat_buyer_rate", pd.Series(dtype="float64"))
    repeat_change = q.get("repeat_buyer_rate_change", pd.Series(dtype="float64"))

    growth = q[sns_growth > 0].copy()
    declining = q[(sns_growth < 0) | (subscriber_growth < 0)].copy()
    buyer_threshold = buyers.quantile(0.25) if buyers.notna().any() else 0
    rate_threshold = repeat_rate.quantile(0.75) if repeat_rate.notna().any() else 0
    high_rate_low_base = q[(repeat_rate >= rate_threshold) & (buyers <= buyer_threshold)].copy()

    summary = {
        "total_last_90d_sns_sales": float(sales.sum(skipna=True)),
        "total_last_90d_new_sns_subscribers": float(q.get("last_90d_new_sns_subscribers", pd.Series(dtype="float64")).sum(skipna=True)),
        "avg_sns_sales_growth_rate": float(sns_growth.mean(skipna=True)) if sns_growth.notna().any() else None,
        "avg_new_sns_subscriber_growth_rate": float(subscriber_growth.mean(skipna=True)) if subscriber_growth.notna().any() else None,
        "growth_product_count": int((sns_growth > 0).sum()),
        "declining_product_count": int(((sns_growth < 0) | (subscriber_growth < 0)).sum()),
        "product_count": int(len(q)),
    }
    repeat_summary = {
        "total_last_90d_buyers": float(buyers.sum(skipna=True)),
        "estimated_last_90d_repeat_customers": float(repeat_customers.sum(skipna=True)),
        "weighted_repeat_purchase_rate": float(repeat_customers.sum(skipna=True) / buyers.sum(skipna=True)) if buyers.sum(skipna=True) else None,
        "avg_repeat_buyer_rate_change": float(repeat_change.mean(skipna=True)) if repeat_change.notna().any() else None,
        "improving_repeat_product_count": int((repeat_change > 0).sum()),
        "declining_repeat_product_count": int((repeat_change < 0).sum()),
    }

    top_cols = [
        "asin",
        "asin_name",
        "short_name",
        "last_90d_sns_sales",
        "sns_sales_growth_rate",
        "last_90d_new_sns_subscribers",
        "new_sns_subscriber_growth_rate",
        "last_90d_sns_repeat_order_customer_rate",
        "first_90d_total_buyers",
        "last_90d_total_buyers",
        "first_90d_repeat_buyer_rate",
        "last_90d_repeat_buyer_rate",
        "first_90d_repeat_customers",
        "last_90d_repeat_customers",
        "repeat_buyer_rate_change",
        "suggested_support",
        "suggested_check",
        "repeat_opportunity",
        "base_note",
        "decline_score",
    ]
    available = [c for c in top_cols if c in q.columns]
    top = q.sort_values("last_90d_sns_sales", ascending=False, na_position="last").head(15)
    growth = growth.sort_values(["last_90d_sns_sales", "sns_sales_growth_rate"], ascending=[False, False], na_position="last").head(15)
    declining = declining.sort_values(["decline_score", "last_90d_sns_sales"], ascending=[True, False], na_position="last").head(15)
    top_repeat = q.sort_values(["last_90d_repeat_customers", "last_90d_repeat_buyer_rate"], ascending=[False, False], na_position="last").head(15)
    top_repeat_rate = q.sort_values(["last_90d_repeat_buyer_rate", "last_90d_total_buyers"], ascending=[False, False], na_position="last").head(10)
    high_rate_low_base = high_rate_low_base.sort_values(["last_90d_repeat_buyer_rate", "last_90d_total_buyers"], ascending=[False, True], na_position="last").head(15)

    return {
        "quarterlySource": meta.get("source"),
        "quarterlyWindowLabel": meta.get("window_label", meta.get("window")),
        "quarterlyWindow": meta.get("window"),
        "quarterlySummary": summary,
        "quarterlyRepeatSummary": repeat_summary,
        "quarterlyTopProducts": records(top[available]),
        "quarterlyGrowthProducts": records(growth[available]),
        "quarterlyDecliningProducts": records(declining[available]),
        "quarterlyTopRepeatProducts": records(top_repeat[available]),
        "quarterlyTopRepeatRateProducts": records(top_repeat_rate[available]),
        "quarterlyHighRateLowBaseProducts": records(high_rate_low_base[available]),
    }


def scatter_records(joined, wide):
    groups = wide[["asin", "action_group", "short_name"]].copy()
    cols = ["month", "asin", "asin_name", "total_retail_sales", "total_ad_spend", "tacos"]
    scat = joined[[c for c in cols if c in joined.columns]].merge(groups, on="asin", how="left")
    scat["action_group"] = scat["action_group"].fillna("Stable / monitor")
    scat["short_name"] = scat["short_name"].fillna(scat["asin_name"].fillna("").str.slice(0, 92))
    return scat


def build_html(wide, full_health, historical, cleanup_summary, joined, months, validation, quarterly):
    latest = months[-1]
    previous = months[-2] if len(months) > 1 else months[-1]
    full_sorted = full_health.sort_values("health_score", ascending=False, na_position="last")
    quarterly_payload = quarterly_analysis_payload(quarterly)
    cross_sell_payload = cross_sell_analysis_payload()
    payload = {
        "months": [{"month": m, "display": month_display(m)} for m in months],
        "latestMonth": latest,
        "previousMonth": previous,
        "monthSummary": month_summary(joined),
        "ytdSummary": ytd_summary(joined),
        "cleanupSummary": records(cleanup_summary),
        "rows": records(wide),
        "scatterRows": records(scatter_records(joined, wide)),
        "healthRows": records(full_sorted),
        "historicalRows": records(historical),
        "groupCriteria": GROUP_CRITERIA,
        "generatedAt": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "validation": validation,
        "crossSell": cross_sell_payload,
        **quarterly_payload,
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    css = """
:root{--ink:#17283b;--ink-strong:#0d2135;--muted:#65758a;--line:#dbe3ea;--line-soft:#e9eef3;--panel:#ffffff;--panel-soft:#f8fafc;--bg:#f2f5f7;--navy:#12324a;--navy-2:#1c4a67;--blue:#3f7898;--green:#438a72;--amber:#be873e;--red:#be5f61;--purple:#776c9f;--teal:#3f8b88;--sky:#91bfd0;--shadow:0 10px 30px rgba(22,45,66,.07);--shadow-soft:0 3px 14px rgba(22,45,66,.055)}
*{box-sizing:border-box}html,body{max-width:100%;overflow-x:hidden}body{margin:0;font-family:Inter,"Segoe UI",Roboto,Arial,sans-serif;background:linear-gradient(180deg,#eef3f6 0,#f6f8fa 260px,#f2f5f7 100%);color:var(--ink);font-size:14px;-webkit-font-smoothing:antialiased}header{background:linear-gradient(118deg,var(--navy) 0%,var(--navy-2) 72%,#2b627c 100%);color:#fff;padding:25px 32px 23px;position:sticky;top:0;z-index:4;box-shadow:0 8px 26px rgba(10,35,54,.16)}header:after{content:"";position:absolute;left:0;right:0;bottom:0;height:1px;background:linear-gradient(90deg,transparent,rgba(255,255,255,.5),transparent)}.header-inner{max-width:1480px;margin:0 auto}h1{margin:0;font-size:27px;line-height:1.15;letter-spacing:-.025em;font-weight:720;overflow-wrap:anywhere}.subtitle{color:rgba(255,255,255,.7);margin:7px 0 0;font-size:12.5px;letter-spacing:.02em;line-height:1.45;max-width:1100px;overflow-wrap:anywhere}main{padding:24px 28px 42px;max-width:1480px;margin:0 auto}.tabs{display:flex;gap:4px;margin:0 0 22px;padding:5px;background:#e4eaf0;border:1px solid rgba(179,193,205,.72);border-radius:13px;width:max-content;max-width:100%;box-shadow:inset 0 1px 2px rgba(25,52,72,.045)}.tab-btn{border:0;border-radius:9px;background:transparent;color:#607287;padding:10px 17px;font-weight:700;cursor:pointer;transition:background .18s ease,color .18s ease,box-shadow .18s ease,transform .18s ease;white-space:nowrap}.tab-btn:hover{color:var(--ink-strong);background:rgba(255,255,255,.48)}.tab-btn:active{transform:translateY(1px)}.tab-btn.active{background:#fff;color:var(--navy);box-shadow:0 2px 9px rgba(24,49,69,.11)}.tab-panel{display:none}.tab-panel.active{display:block}.controls{display:grid;grid-template-columns:minmax(220px,1fr) 180px;gap:14px;margin:0 0 20px;align-items:end;background:rgba(255,255,255,.86);border:1px solid var(--line);border-radius:14px;padding:15px 16px;box-shadow:var(--shadow-soft);backdrop-filter:blur(8px)}.control label{display:block;font-size:11px;color:#586a7e;margin-bottom:7px;font-weight:750;text-transform:uppercase;letter-spacing:.045em}input,select{width:100%;border:1px solid #cfd9e2;border-radius:9px;background:#fff;padding:10px 12px;color:var(--ink);font-size:13px;outline:none;transition:border-color .18s ease,box-shadow .18s ease}input:hover,select:hover{border-color:#9eb3c2}input:focus,select:focus{border-color:var(--blue);box-shadow:0 0 0 3px rgba(63,120,152,.14)}.kpis{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:14px;margin-bottom:20px}.card,.section{background:rgba(255,255,255,.94);border:1px solid rgba(213,223,231,.92);border-radius:15px;box-shadow:var(--shadow-soft);min-width:0}.card{padding:17px 18px;position:relative;overflow:hidden;transition:transform .18s ease,box-shadow .18s ease}.card:before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:linear-gradient(180deg,var(--blue),var(--teal));opacity:.72}.card:hover{transform:translateY(-1px);box-shadow:var(--shadow)}.kpi-label{color:#6a798b;font-size:10.5px;font-weight:750;text-transform:uppercase;letter-spacing:.075em}.kpi-value{font-size:25px;font-weight:730;letter-spacing:-.025em;margin-top:9px;color:var(--ink-strong);font-variant-numeric:tabular-nums}.kpi-sub{color:var(--muted);font-size:11.5px;margin-top:6px;line-height:1.35}.grid{display:grid;grid-template-columns:repeat(2,minmax(320px,1fr));gap:18px}.section{padding:20px;min-height:320px;box-shadow:var(--shadow);transition:border-color .18s ease}.section:hover{border-color:#c8d5df}.section.compact{min-height:auto;background:linear-gradient(135deg,#f9fbfc,#f2f7f9);border-left:3px solid var(--blue)}.section.wide{grid-column:1/-1}.section.half{grid-column:auto}.section h2{margin:0 0 11px;font-size:16px;line-height:1.3;letter-spacing:-.012em;color:var(--ink-strong)}.section-head{display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:11px}.section-head h2{margin:0}.mini-select{max-width:180px;padding:8px 10px}.chart{width:100%;height:260px;display:block}.legend{display:flex;gap:18px;flex-wrap:wrap;margin-top:9px;color:var(--muted);font-size:11.5px}.legend span:before{content:"";width:9px;height:9px;border-radius:3px;display:inline-block;margin-right:7px;vertical-align:-1px;background:var(--swatch)}.table-wrap{overflow:auto;max-height:520px;border:1px solid var(--line);border-radius:10px;background:#fff;scrollbar-color:#aebfcb #eef3f6;scrollbar-width:thin}table{border-collapse:separate;border-spacing:0;width:100%;font-size:12px;background:#fff}th,td{border-bottom:1px solid var(--line-soft);padding:10px 11px;text-align:left;vertical-align:top;line-height:1.4}th{position:sticky;top:0;background:#edf3f6;z-index:2;color:#405469;font-size:10.5px;text-transform:uppercase;letter-spacing:.052em;font-weight:760}tbody tr{transition:background .12s ease}tbody tr:hover{background:#f5f9fb}tbody tr:last-child td{border-bottom:0}td.num{text-align:right;font-variant-numeric:tabular-nums}.badge{display:inline-block;border-radius:999px;padding:4px 9px;font-size:10.5px;font-weight:720;white-space:nowrap;border:1px solid transparent}.Scale{background:#e4f2ec;color:#286c55;border-color:#c8e3d8}.Efficiency{background:#f8e8e7;color:#93494c;border-color:#efd1d0}.Acquisition{background:#e6eff5;color:#38677f;border-color:#ccdfe9}.Halo{background:#eeeaf5;color:#655a8b;border-color:#ded7eb}.Watchlist{background:#f8efdf;color:#8b662f;border-color:#eddcb9}.Stable{background:#e7f1f3;color:#397276;border-color:#cee3e5}.note,footer{color:var(--muted);font-size:11.5px;line-height:1.5}.axis{stroke:#aebbc7;stroke-width:1}.gridline{stroke:#e8eef2;stroke-width:1}.label{fill:#65758a;font-size:10.5px}.tooltip{position:fixed;display:none;pointer-events:none;background:rgba(13,33,53,.96);color:white;border:1px solid rgba(255,255,255,.13);border-radius:9px;padding:9px 11px;font-size:11.5px;line-height:1.45;max-width:320px;z-index:20;box-shadow:0 14px 30px rgba(12,32,49,.24);backdrop-filter:blur(8px)}.cs-traffic-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:20px;align-items:start}.cs-traffic-grid .chart{height:420px}.cs-traffic-table{min-width:0}.cs-traffic-table th,.cs-traffic-table td{font-size:10.8px}.cs-controls{grid-template-columns:minmax(260px,1fr) minmax(260px,1fr);box-shadow:none;background:var(--panel-soft);margin-top:15px}.cs-row-selected{background:#e9f3f6!important;box-shadow:inset 3px 0 0 var(--blue)}.cs-kpis{margin-top:14px}.cs-traffic-wrap{height:420px;max-height:420px}.cs-flow-wrap{max-height:540px}footer{margin-top:24px;padding:15px 4px 4px;border-top:1px solid var(--line)}::-webkit-scrollbar{width:9px;height:9px}::-webkit-scrollbar-track{background:#eef3f6;border-radius:10px}::-webkit-scrollbar-thumb{background:#b6c5cf;border:2px solid #eef3f6;border-radius:10px}::-webkit-scrollbar-thumb:hover{background:#96aab8}
@media(max-width:1000px){.cs-traffic-grid{grid-template-columns:1fr}.cs-traffic-grid .chart{height:360px}.cs-traffic-wrap{height:420px}}
@media(max-width:900px){header{position:static;padding:21px 18px}main{padding:18px 16px 32px}.tabs{overflow:auto;width:100%}.tab-btn{flex:1}.controls{grid-template-columns:1fr}.kpis{grid-template-columns:repeat(2,minmax(130px,1fr))}.grid{grid-template-columns:minmax(0,1fr)}.section{min-height:auto;padding:17px}.section-head{align-items:flex-start;flex-direction:column}.mini-select{max-width:100%}}@media(max-width:560px){.kpis{grid-template-columns:1fr}h1{font-size:22px}.tab-btn{padding:9px 12px}.card{padding:16px}.kpi-value{font-size:23px}}
"""
    js = """
const data=window.DASHBOARD_DATA,colors={blue:'#3f7898',green:'#438a72',amber:'#be873e',red:'#be5f61',purple:'#776c9f',teal:'#3f8b88',sky:'#91bfd0',gray:'#718195'};const $=id=>document.getElementById(id);const money=v=>v==null||Number.isNaN(v)?'n/a':new Intl.NumberFormat('en-CA',{style:'currency',currency:'CAD',maximumFractionDigits:0}).format(v);const num=v=>v==null||Number.isNaN(v)?'n/a':new Intl.NumberFormat('en-CA',{maximumFractionDigits:0}).format(v);const days=v=>v==null||Number.isNaN(v)?'n/a':new Intl.NumberFormat('en-CA',{maximumFractionDigits:0}).format(v);const pct=v=>v==null||Number.isNaN(v)?'n/a':`${(v*100).toFixed(1)}%`;const cut=(s,n=64)=>!s?'':s.length>n?s.slice(0,n-1)+'...':s;const tip=$('tooltip');function show(e,h){tip.innerHTML=h;tip.style.display='block';tip.style.left=Math.min(e.clientX+14,innerWidth-340)+'px';tip.style.top=e.clientY+14+'px'}function hide(){tip.style.display='none'}function svg(n,a={}){const e=document.createElementNS('http://www.w3.org/2000/svg',n);Object.entries(a).forEach(([k,v])=>e.setAttribute(k,v));return e}function clear(id){const s=$(id);s.innerHTML='';return s}function text(s,x,y,t,c='label',a='start'){const e=svg('text',{x,y,class:c,'text-anchor':a});e.textContent=t;s.appendChild(e)}function filtered(){const q=$('searchBox').value.trim().toLowerCase();return data.rows.filter(r=>!q||`${r.asin} ${r.asin_name||''}`.toLowerCase().includes(q))}function max(rows,k){return Math.max(1,...rows.map(r=>Number(r[k])||0))}function badge(g){const c=(g||'Stable').split(' ')[0];return`<span class="badge ${c}">${g||'Stable / monitor'}</span>`}
function bars(id,rows,key,color,fmt=money){const s=clear(id),w=s.clientWidth||600,h=s.clientHeight||260,m={l:145,r:86,t:10,b:26};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const mx=max(rows,key),bh=Math.max(8,(h-m.t-m.b)/Math.max(rows.length,1)-5);[0,.25,.5,.75,1].forEach(p=>s.appendChild(svg('line',{x1:m.l+p*(w-m.l-m.r),y1:m.t,x2:m.l+p*(w-m.l-m.r),y2:h-m.b,class:'gridline'})));rows.forEach((r,i)=>{const y=m.t+i*(bh+5),v=Number(r[key])||0,bw=v/mx*(w-m.l-m.r);text(s,m.l-8,y+bh-1,cut(r.asin,24),'label','end');const rect=svg('rect',{x:m.l,y,width:Math.max(1,bw),height:bh,rx:3,fill:color});rect.onmousemove=e=>show(e,`<b>${r.asin}</b><br>${cut(r.short_name||r.asin_name||'',90)}<br>${fmt(v)}`);rect.onmouseleave=hide;s.appendChild(rect);text(s,Math.min(m.l+bw+5,w-80),y+bh-1,fmt(v))})}
function valueBars(id,rows,key,color,month){const s=clear(id),w=s.clientWidth||600,h=s.clientHeight||260,m={l:145,r:86,t:10,b:26};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const mx=max(rows,key),bh=Math.max(8,(h-m.t-m.b)/Math.max(rows.length,1)-5);[0,.25,.5,.75,1].forEach(p=>s.appendChild(svg('line',{x1:m.l+p*(w-m.l-m.r),y1:m.t,x2:m.l+p*(w-m.l-m.r),y2:h-m.b,class:'gridline'})));rows.forEach((r,i)=>{const y=m.t+i*(bh+5),v=Number(r[key])||0,sales=Number(r[`total_retail_sales_${month}`])||0,customers=Number(r[`unique_customers_${month}`])||0,bw=v/mx*(w-m.l-m.r);text(s,m.l-8,y+bh-1,cut(r.asin,24),'label','end');const rect=svg('rect',{x:m.l,y,width:Math.max(1,bw),height:bh,rx:3,fill:color});rect.onmousemove=e=>show(e,`<b>${r.asin}</b><br>${cut(r.short_name||r.asin_name||'',90)}<br>Sales/customer: ${money(v)}<br>Total sales: ${money(sales)}<br>Unique customers: ${num(customers)}`);rect.onmouseleave=hide;s.appendChild(rect);text(s,Math.min(m.l+bw+5,w-80),y+bh-1,money(v))})}
function scatterGeneric(id,rows,xKey,yKey,colorKey,xLabel,yLabel,tipFn){const s=clear(id),w=s.clientWidth||600,h=s.clientHeight||260,m={l:58,r:18,t:12,b:42};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const valid=rows.filter(r=>r[xKey]!=null&&r[yKey]!=null),xm=max(valid,xKey),ym=Math.max(.01,...valid.map(r=>Number(r[yKey])||0));[0,.25,.5,.75,1].forEach(p=>{const x=m.l+p*(w-m.l-m.r),y=h-m.b-p*(h-m.t-m.b);s.appendChild(svg('line',{x1:x,y1:m.t,x2:x,y2:h-m.b,class:'gridline'}));s.appendChild(svg('line',{x1:m.l,y1:y,x2:w-m.r,y2:y,class:'gridline'}))});s.appendChild(svg('line',{x1:m.l,y1:h-m.b,x2:w-m.r,y2:h-m.b,class:'axis'}));s.appendChild(svg('line',{x1:m.l,y1:m.t,x2:m.l,y2:h-m.b,class:'axis'}));text(s,(w+m.l-m.r)/2,h-8,xLabel,'label','middle');text(s,10,16,yLabel);valid.forEach(r=>{const x=m.l+(Number(r[xKey])||0)/xm*(w-m.l-m.r),y=h-m.b-(Number(r[yKey])||0)/ym*(h-m.t-m.b),c=colorKey?colorKey(r):colors.blue,d=svg('circle',{cx:x,cy:y,r:4.5,fill:c,opacity:.78});d.onmousemove=e=>show(e,tipFn(r));d.onmouseleave=hide;s.appendChild(d)})}
function combo(){const s=clear('salesSpendChart'),rows=data.monthSummary,w=s.clientWidth||600,h=s.clientHeight||260,m={l:58,r:22,t:14,b:42};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const mx=Math.max(max(rows,'total_sales'),max(rows,'ad_spend'));[0,.25,.5,.75,1].forEach(p=>{const y=h-m.b-p*(h-m.t-m.b);s.appendChild(svg('line',{x1:m.l,y1:y,x2:w-m.r,y2:y,class:'gridline'}));text(s,m.l-8,y+4,money(mx*p),'label','end')});rows.forEach((r,i)=>{const slot=(w-m.l-m.r)/rows.length,x0=m.l+i*slot+slot*.18,bw=Math.min(44,slot*.22),adH=(r.ad_sales||0)/mx*(h-m.t-m.b),orgH=(r.organic_sales||0)/mx*(h-m.t-m.b),spendH=(r.ad_spend||0)/mx*(h-m.t-m.b);const ad=svg('rect',{x:x0,y:h-m.b-adH,width:bw,height:adH,rx:3,fill:colors.blue});ad.onmousemove=e=>show(e,`<b>${r.month}</b><br>Ad-attributed sales: ${money(r.ad_sales)}<br>${pct(r.ad_sales/r.total_sales)} of total sales`);ad.onmouseleave=hide;s.appendChild(ad);const org=svg('rect',{x:x0,y:h-m.b-adH-orgH,width:bw,height:orgH,rx:3,fill:colors.sky});org.onmousemove=e=>show(e,`<b>${r.month}</b><br>Organic sales: ${money(r.organic_sales)}<br>${pct(r.organic_sales/r.total_sales)} of total sales`);org.onmouseleave=hide;s.appendChild(org);const spend=svg('rect',{x:x0+bw+8,y:h-m.b-spendH,width:bw*.65,height:spendH,rx:3,fill:colors.amber});spend.onmousemove=e=>show(e,`<b>${r.month}</b><br>Ad spend: ${money(r.ad_spend)}`);spend.onmouseleave=hide;s.appendChild(spend);text(s,x0+bw,h-16,r.month,'label','middle')})}
function scatter(){const month=monthFilter.value,display=(data.months.find(m=>m.month===month)||{}).display||month;$('scatterTitle').textContent=`TACOS Vs. Sales: ${display}`;const rows=data.scatterRows.filter(r=>r.month===month);scatterGeneric('scatterChart',rows,'total_retail_sales','tacos',r=>r.action_group==='Efficiency risk'?colors.red:r.action_group==='Scale winners'?colors.green:r.action_group==='Acquisition engines'?colors.blue:r.action_group==='Halo opportunity'?colors.purple:colors.teal,'Sales','TACOS',r=>`<b>${r.asin}</b><br>${cut(r.short_name,90)}<br>Sales: ${money(r.total_retail_sales)}<br>TACOS: ${pct(r.tacos)}<br>Ad spend: ${money(r.total_ad_spend)}<br>${r.action_group}`)}
function kpis(){const r=data.monthSummary.find(x=>x.month===$('monthFilter').value)||data.monthSummary[data.monthSummary.length-1],idx=data.monthSummary.findIndex(x=>x.month===r.month),p=idx>0?data.monthSummary[idx-1]:null,d=p?r.total_sales-p.total_sales:null,y=data.ytdSummary;$('kpiSales').textContent=money(r.total_sales);$('kpiSalesSub').textContent=d==null?r.month:`${r.month}, ${d>=0?'+':''}${money(d)} vs ${p.month}`;$('kpiSpend').textContent=money(r.ad_spend);$('kpiTacos').textContent=pct(r.tacos);$('kpiAdSales').textContent=money(r.ad_sales);$('kpiOrganic').textContent=money(r.organic_sales);$('kpiCustomers').textContent=num(r.unique_customers);$('kpiHalo').textContent=money(r.halo_sales);$('kpiAsins').textContent=num(r.asins);$('kpiYtdTacos').textContent=pct(y.tacos);const q=data.quarterlySummary||{},rp=data.quarterlyRepeatSummary||{};$('qSales').textContent=money(q.total_last_90d_sns_sales);$('qSubscribers').textContent=num(q.total_last_90d_new_sns_subscribers);$('qSnsGrowth').textContent=pct(q.avg_sns_sales_growth_rate);$('qSubscriberGrowth').textContent=pct(q.avg_new_sns_subscriber_growth_rate);$('qGrowthCount').textContent=num(q.growth_product_count);$('qDecliningCount').textContent=num(q.declining_product_count);$('rpBuyers').textContent=num(rp.total_last_90d_buyers);$('rpCustomers').textContent=num(rp.estimated_last_90d_repeat_customers);$('rpWeightedRate').textContent=pct(rp.weighted_repeat_purchase_rate);$('rpAvgChange').textContent=pct(rp.avg_repeat_buyer_rate_change);$('rpImproving').textContent=num(rp.improving_repeat_product_count);$('rpDeclining').textContent=num(rp.declining_repeat_product_count);}function tables(){const rows=filtered(),latest=data.latestMonth,prev=data.previousMonth;$('rowCount').textContent=`${num(rows.length)} ASINs shown`;$('summaryBody').innerHTML=rows.slice(0,120).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name,86)}</span></td><td>${badge(r.action_group)}<br><span class="note">${cut(r.action_reason,92)}</span></td><td class="num">${money(r[`total_retail_sales_${prev}`])}</td><td class="num">${money(r[`total_retail_sales_${latest}`])}</td><td class="num">${days(r.total_days_supply_open_shipments)}</td><td class="num">${days(r.afn_days_supply)}</td><td class="num">${money(r.total_retail_sales_mom_change)}</td><td class="num">${pct(r.total_retail_sales_mom_pct_change)}</td><td class="num">${money(r[`total_ad_spend_${latest}`])}</td><td class="num">${pct(r[`tacos_${latest}`])}</td><td class="num">${pct(r[`ntb_customer_pct_${latest}`])}</td><td class="num">${money(r[`halo_sales_${latest}`])}</td></tr>`).join('')||'<tr><td colspan="12">No rows match the current filters.</td></tr>';const grouped=Object.entries(rows.reduce((a,r)=>{a[r.action_group]=a[r.action_group]||{count:0,sales:0,spend:0};a[r.action_group].count++;a[r.action_group].sales+=Number(r[`total_retail_sales_${latest}`])||0;a[r.action_group].spend+=Number(r[`total_ad_spend_${latest}`])||0;return a},{})).sort((a,b)=>b[1].sales-a[1].sales);$('actionBody').innerHTML=grouped.map(([g,v])=>`<tr><td>${badge(g)}</td><td>${data.groupCriteria[g]||''}</td><td class="num">${num(v.count)}</td><td class="num">${money(v.sales)}</td><td class="num">${money(v.spend)}</td><td class="num">${pct(v.sales?v.spend/v.sales:null)}</td></tr>`).join('');$('riskBody').innerHTML=data.healthRows.slice().sort((a,b)=>(b.ytd_total_retail_sales||0)-(a.ytd_total_retail_sales||0)).slice(0,140).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${money(r[`total_retail_sales_${latest}`])}</td><td class="num">${money(r.ytd_total_retail_sales)}</td><td class="num">${pct(r.churn_rate_180d)}</td><td class="num">${pct(r.repeat_purchase_rate_180d)}</td><td class="num">${money(r.avg_sales_per_unique_customer)}</td><td>${r.yearly_risk_segment||'Monitor'}</td><td>${r.recommended_action}</td></tr>`).join('');$('historicalBody').innerHTML=data.historicalRows.slice(0,160).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.asin_name,86)}</span></td><td>${r.source_context}</td><td class="num">${pct(r.sns_sales_growth_rate)}</td><td class="num">${pct(r.repeat_purchase_rate_180d)}</td><td class="num">${pct(r.churn_rate_180d)}</td><td class="num">${money(r.avg_sales_per_unique_customer)}</td></tr>`).join('');$('qSource').textContent=`Source: ${data.quarterlySource||'Quarterly CSV'} (${data.quarterlyWindowLabel||data.quarterlyWindow||''})`;$('qTopBody').innerHTML=(data.quarterlyTopProducts||[]).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${money(r.last_90d_sns_sales)}</td><td class="num">${pct(r.sns_sales_growth_rate)}</td><td class="num">${num(r.last_90d_new_sns_subscribers)}</td><td class="num">${pct(r.new_sns_subscriber_growth_rate)}</td><td class="num">${pct(r.last_90d_sns_repeat_order_customer_rate)}</td></tr>`).join('');$('qGrowthBody').innerHTML=(data.quarterlyGrowthProducts||[]).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${money(r.last_90d_sns_sales)}</td><td class="num">${pct(r.sns_sales_growth_rate)}</td><td class="num">${pct(r.new_sns_subscriber_growth_rate)}</td><td class="num">${pct(r.repeat_buyer_rate_change)}</td></tr>`).join('');$('qDecliningBody').innerHTML=(data.quarterlyDecliningProducts||[]).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${money(r.last_90d_sns_sales)}</td><td class="num">${pct(r.sns_sales_growth_rate)}</td><td class="num">${pct(r.new_sns_subscriber_growth_rate)}</td><td class="num">${pct(r.repeat_buyer_rate_change)}</td></tr>`).join('');$('rpTopBody').innerHTML=(data.quarterlyTopRepeatProducts||[]).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${num(r.last_90d_total_buyers)}</td><td class="num">${num(r.last_90d_repeat_customers)}</td><td class="num">${pct(r.last_90d_repeat_buyer_rate)}</td><td class="num">${pct(r.repeat_buyer_rate_change)}</td><td class="num">${money(r.last_90d_sns_sales)}</td></tr>`).join('');$('rpLowBaseBody').innerHTML=(data.quarterlyHighRateLowBaseProducts||[]).map(r=>`<tr><td><b>${r.asin}</b><br><span class="note">${cut(r.short_name||r.asin_name,86)}</span></td><td class="num">${num(r.last_90d_total_buyers)}</td><td class="num">${num(r.last_90d_repeat_customers)}</td><td class="num">${pct(r.last_90d_repeat_buyer_rate)}</td><td class="num">${pct(r.repeat_buyer_rate_change)}</td><td class="num">${money(r.last_90d_sns_sales)}</td></tr>`).join('')}function cleanup(){$('cleanupBody').innerHTML=data.cleanupSummary.map(r=>`<tr><td>${r.source_folder}</td><td>${r.file}</td><td>${r.month}</td><td>${r.dataset_type}</td><td class="num">${num(r.original_rows)}</td><td class="num">${num(r.removed_blank_asin_rows)}</td><td class="num">${num(r.remaining_rows)}</td><td class="num">${num(r.unique_asins)}</td></tr>`).join('')}

function csMoney(v){return v==null||Number.isNaN(v)?'n/a':new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',minimumFractionDigits:0,maximumFractionDigits:0}).format(v)}
function csMoney2(v){return v==null||Number.isNaN(v)?'n/a':new Intl.NumberFormat('en-US',{style:'currency',currency:'USD',minimumFractionDigits:2,maximumFractionDigits:2}).format(v)}
function csProductCell(name,asin){return `<b>${cut(name||asin||'',92)}</b><br><span class="note">${asin||''}</span>`}
function csSetupControls(){if(!data.crossSell||!$('csAdvertisedSelect'))return;const advs=data.crossSell.traffic||[];$('csAdvertisedSelect').innerHTML=advs.map(r=>`<option value="${r.advertised_asin}">${cut(r.advertised_product_name||r.advertised_asin,110)}</option>`).join('');$('csAdvertisedSelect').addEventListener('change',()=>{csUpdateCampaignOptions();renderCrossSell()});$('csCampaignSelect').addEventListener('change',renderCrossSell);csUpdateCampaignOptions()}
function csUpdateCampaignOptions(){if(!data.crossSell||!$('csCampaignSelect'))return;const adv=$('csAdvertisedSelect').value,current=$('csCampaignSelect').value,camps=(data.crossSell.campaign_summary||[]).filter(r=>r.advertised_asin===adv&&Number(r.cross_sell_sales)>0).sort((a,b)=>(b.cross_sell_sales||0)-(a.cross_sell_sales||0));$('csCampaignSelect').innerHTML='<option value="">All campaigns - product export</option>'+camps.map(r=>`<option value="${String(r.campaign).replace(/"/g,'&quot;')}">${cut(r.campaign,90)} - ${csMoney(r.cross_sell_sales)}</option>`).join('');if(camps.some(r=>r.campaign===current))$('csCampaignSelect').value=current}
function csBars(){if(!data.crossSell||!$('csTrafficChart'))return;const rows=(data.crossSell.traffic||[]).slice(0,12),s=clear('csTrafficChart'),w=s.clientWidth||600,h=s.clientHeight||300,m={l:190,r:78,t:8,b:24};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const mx=max(rows,'cross_sell_sales'),bh=Math.max(9,(h-m.t-m.b)/Math.max(rows.length,1)-5);[0,.25,.5,.75,1].forEach(p=>s.appendChild(svg('line',{x1:m.l+p*(w-m.l-m.r),y1:m.t,x2:m.l+p*(w-m.l-m.r),y2:h-m.b,class:'gridline'})));rows.forEach((r,i)=>{const y=m.t+i*(bh+5),v=Number(r.cross_sell_sales)||0,bw=v/mx*(w-m.l-m.r);text(s,m.l-8,y+bh-1,cut(r.advertised_product_name||r.advertised_asin,30),'label','end');const rect=svg('rect',{x:m.l,y,width:Math.max(1,bw),height:bh,rx:3,fill:colors.blue});rect.onmousemove=e=>show(e,`<b>${r.advertised_asin}</b><br>${cut(r.advertised_product_name||'',120)}<br>Same product: ${csMoney2(r.same_product_sales)}<br>Cross-sell: ${csMoney2(r.cross_sell_sales)}<br>Cross-sell %: ${pct(r.cross_sell_share)}`);rect.onmouseleave=hide;s.appendChild(rect);text(s,Math.min(m.l+bw+5,w-82),y+bh-1,csMoney(v))})}
function renderCrossSellTraffic(){if(!data.crossSell||!$('csTrafficBody'))return;csBars();$('csTrafficBody').innerHTML=(data.crossSell.traffic||[]).slice(0,30).map(r=>`<tr><td>${csProductCell(r.advertised_product_name,r.advertised_asin)}</td><td class="num">${csMoney2(r.same_product_sales)}</td><td class="num">${csMoney2(r.cross_sell_sales)}</td><td class="num">${pct(r.cross_sell_share)}</td><td>${r.top_purchased_asin?csProductCell(r.top_purchased_product_name,r.top_purchased_asin):'-'}</td></tr>`).join('')}
function renderCrossSellFlows(){if(!data.crossSell||!$('csAdvertisedSelect'))return;const adv=$('csAdvertisedSelect').value,campaign=$('csCampaignSelect').value,traffic=(data.crossSell.traffic||[]).find(r=>r.advertised_asin===adv)||{},rows=(campaign?(data.crossSell.campaign_pairs||[]).filter(r=>r.advertised_asin===adv&&r.campaign===campaign):(data.crossSell.pairs||[]).filter(r=>r.advertised_asin===adv)).slice().sort((a,b)=>(b.sales||0)-(a.sales||0)),total=rows.reduce((s,r)=>s+(Number(r.sales)||0),0),customers=rows.reduce((s,r)=>s+(Number(r.pair_customer_count)||0),0),breadth=new Set(rows.map(r=>r.purchased_asin)).size;$('csFlowSales').textContent=csMoney2(total);$('csSameSales').textContent=csMoney2(traffic.same_product_sales||0);$('csFlowCustomers').textContent=num(customers);$('csFlowBreadth').textContent=num(breadth);$('csFlowNote').textContent=campaign?`Selected campaign: ${campaign}. Product flows use campaign-level visible rows and may be reduced by privacy suppression.`:'All campaigns uses the product-level export, which preserves more visible ASIN-pair detail.';$('csFlowBody').innerHTML=rows.length?rows.slice(0,50).map(r=>`<tr><td>${csProductCell(r.purchased_product_name,r.purchased_asin)}</td><td class="num">${csMoney2(r.sales)}</td><td class="num">${num(r.pair_customer_count)}</td><td class="num">${num(r.units)}</td><td class="num">${pct(total?r.sales/total:null)}</td><td class="num">${csMoney2(r.click_sales)}</td><td class="num">${csMoney2(r.view_sales)}</td></tr>`).join(''):'<tr><td colspan="7">No visible product flows for this selection.</td></tr>';const camps=(data.crossSell.campaign_summary||[]).filter(r=>r.advertised_asin===adv&&Number(r.cross_sell_sales)>0).sort((a,b)=>(b.cross_sell_sales||0)-(a.cross_sell_sales||0));$('csCampaignBody').innerHTML=camps.length?camps.map(r=>`<tr class="${campaign===r.campaign?'cs-row-selected':''}" data-campaign="${String(r.campaign).replace(/"/g,'&quot;')}"><td>${r.campaign}</td><td class="num">${csMoney2(r.cross_sell_sales)}</td><td class="num">${csMoney2(r.total_attributed_sales)}</td><td class="num">${pct(r.cross_sell_share)}</td><td class="num">${num(r.pair_customer_count)}</td><td class="num">${csMoney2(r.click_sales)}</td><td class="num">${csMoney2(r.view_sales)}</td></tr>`).join(''):'<tr><td colspan="7">No named, visible campaign rows for this ASIN.</td></tr>';document.querySelectorAll('#csCampaignBody tr[data-campaign]').forEach(tr=>tr.addEventListener('click',()=>{$('csCampaignSelect').value=tr.dataset.campaign;renderCrossSell()}))}
function renderCrossSell(){if(!data.crossSell)return;const m=data.crossSell.meta||{};if($('csSource'))$('csSource').textContent=`Sources: ${data.crossSell.source_product||'crosssell.csv'} and ${data.crossSell.source_campaign||'crossell_campaign.csv'}. Raw cross-sell sales ${csMoney2(m.raw_cross_sell_sales)}; visible pair sales ${csMoney2(m.visible_cross_sell_sales)}.`;renderCrossSellTraffic();renderCrossSellFlows()}
function setupControls(){const opts=data.months.map(m=>`<option value="${m.month}">${m.display}</option>`).join('');$('monthFilter').innerHTML=opts;$('monthFilter').value=data.latestMonth;csSetupControls()}
function monthlyTrend(){const select=$('monthlyTrendMetric'),metric=select?select.value:'ad_spend',configs={ad_spend:{title:'Monthly Ad Spend Trend',key:'ad_spend',color:colors.amber,fmt:money,note:'Monthly advertising spend across all active ASIN rows.'},tacos:{title:'Monthly TACOS Trend',key:'tacos',color:colors.red,fmt:pct,note:'Bars show monthly TACOS; dashed line shows blended YTD TACOS benchmark.'},unique_customers:{title:'Monthly Unique Customers',key:'unique_customers',color:colors.green,fmt:num,note:'Unique customers summed across monthly ASIN rows.'},ntb_sales:{title:'Monthly NTB Sales',key:'ntb_sales',color:colors.teal,fmt:money,note:'Uses available monthly NTB files; any future missing NTB month is treated as 0.'}},cfg=configs[metric]||configs.ad_spend;$('monthlyTrendTitle').textContent=cfg.title;$('monthlyTrendNote').textContent=cfg.note;const s=clear('monthlyTrendChart'),rows=data.monthSummary,w=s.clientWidth||900,h=s.clientHeight||280,m={l:72,r:34,t:18,b:42};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const benchmark=metric==='tacos'?Number(data.ytdSummary.tacos)||0:null,rawMax=Math.max(max(rows,cfg.key),benchmark||0)||1;let mx=rawMax;if(metric==='tacos'){const step=.025;mx=Math.ceil((rawMax*1.25)/step)*step;mx=Math.max(.1,Math.min(.25,mx))}const ticks=metric==='tacos'?[0,.25,.5,.75,1]:[0,.25,.5,.75,1];ticks.forEach(p=>{const y=h-m.b-p*(h-m.t-m.b);s.appendChild(svg('line',{x1:m.l,y1:y,x2:w-m.r,y2:y,class:'gridline'}));text(s,m.l-8,y+4,cfg.fmt(mx*p),'label','end')});if(benchmark!=null){const y=h-m.b-benchmark/mx*(h-m.t-m.b);s.appendChild(svg('line',{x1:m.l,y1:y,x2:w-m.r,y2:y,stroke:colors.gray,'stroke-width':2,'stroke-dasharray':'6 5'}));text(s,w-m.r,y-6,`YTD ${cfg.fmt(benchmark)}`,'label','end')}rows.forEach((r,i)=>{const slot=(w-m.l-m.r)/rows.length,x=m.l+i*slot+slot*.28,bw=Math.min(46,slot*.42),v=Number(r[cfg.key])||0,bh=v/mx*(h-m.t-m.b);const rect=svg('rect',{x,y:h-m.b-bh,width:bw,height:bh,rx:4,fill:cfg.color});rect.onmousemove=e=>show(e,`<b>${r.month_display}</b><br>${cfg.title}: ${cfg.fmt(v)}${benchmark!=null?`<br>YTD TACOS: ${cfg.fmt(benchmark)}`:''}`);rect.onmouseleave=hide;s.appendChild(rect);text(s,x+bw/2,h-16,r.month.slice(5),'label','middle')})}
function setupTabs(){document.querySelectorAll('.tab-btn').forEach(btn=>btn.addEventListener('click',()=>{document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));document.querySelectorAll('.tab-panel').forEach(p=>p.classList.remove('active'));btn.classList.add('active');$(btn.dataset.tab).classList.add('active');charts()}))}
function declineBars(id,rows){const chartRows=(rows||[]).map(r=>Object.assign({},r,{decline_abs:Math.abs(Math.min(Number(r.sns_sales_growth_rate)||0,Number(r.new_sns_subscriber_growth_rate)||0))})).filter(r=>r.decline_abs>0).slice(0,10);bars(id,chartRows,'decline_abs',colors.red,pct)}
function quarterlyCharts(){bars('qTopSalesChart',(data.quarterlyTopProducts||[]).slice(0,10),'last_90d_sns_sales',colors.blue,money);bars('rpTopRepeatChart',(data.quarterlyTopRepeatRateProducts||[]).slice(0,10),'last_90d_repeat_buyer_rate',colors.green,pct);if($('qDeclineChart'))declineBars('qDeclineChart',data.quarterlyDecliningProducts||[])}
function riskMatrix(){const s=clear('retentionRiskChart'),rows=data.healthRows,w=s.clientWidth||600,h=s.clientHeight||260,m={l:58,r:18,t:18,b:42};s.setAttribute('viewBox',`0 0 ${w} ${h}`);const xKey='ytd_total_retail_sales',yKey='churn_rate_180d',xm=max(rows,xKey),ym=1,xMid=m.l+(w-m.l-m.r)*.55,yMid=h-m.b-(h-m.t-m.b)*.8;s.appendChild(svg('line',{x1:xMid,y1:m.t,x2:xMid,y2:h-m.b,stroke:'#cbd5e1','stroke-dasharray':'4 4'}));s.appendChild(svg('line',{x1:m.l,y1:yMid,x2:w-m.r,y2:yMid,stroke:'#cbd5e1','stroke-dasharray':'4 4'}));s.appendChild(svg('line',{x1:m.l,y1:h-m.b,x2:w-m.r,y2:h-m.b,class:'axis'}));s.appendChild(svg('line',{x1:m.l,y1:m.t,x2:m.l,y2:h-m.b,class:'axis'}));text(s,(w+m.l-m.r)/2,h-8,'YTD sales','label','middle');text(s,10,16,'Churn');text(s,xMid+6,yMid-8,'Urgent risk','label');text(s,xMid+6,yMid+18,'Strong products','label');rows.filter(r=>r[xKey]!=null&&r[yKey]!=null).forEach(r=>{const x=m.l+(Number(r[xKey])||0)/xm*(w-m.l-m.r),y=h-m.b-(Number(r[yKey])||0)/ym*(h-m.t-m.b),c=r.yearly_risk_segment==='Urgent retention risk'?colors.red:r.yearly_risk_segment==='Strong product'?colors.green:r.yearly_risk_segment==='Niche but healthy'?colors.teal:colors.gray,d=svg('circle',{cx:x,cy:y,r:4.5,fill:c,opacity:.78});d.onmousemove=e=>show(e,`<b>${r.asin}</b><br>${cut(r.short_name||r.asin_name,90)}<br>YTD sales: ${money(r.ytd_total_retail_sales)}<br>Churn: ${pct(r.churn_rate_180d)}<br>${r.yearly_risk_segment}`);d.onmouseleave=hide;s.appendChild(d)})}
function charts(){const rows=filtered(),month=$('monthFilter').value,monthIdx=data.months.findIndex(m=>m.month===month),prev=monthIdx>0?data.months[monthIdx-1].month:null,display=(data.months.find(m=>m.month===month)||{}).display||month,latest=data.latestMonth;$('topSalesTitle').textContent=`Top ASINs By Sales: ${display}`;$('momTitle').textContent=prev?`MoM Sales Growth: ${display} vs ${(data.months.find(m=>m.month===prev)||{}).display||prev}`:`MoM Sales Growth: ${display}`;$('ntbTitle').textContent=`NTB Contribution: ${display}`;$('haloTitle').textContent=`Halo Sales Opportunity: ${display}`;$('customerValueTitle').textContent=`Customer Value By ASIN: ${display}`;bars('topSalesChart',rows.slice().sort((a,b)=>(b[`total_retail_sales_${month}`]||0)-(a[`total_retail_sales_${month}`]||0)).slice(0,10),`total_retail_sales_${month}`,colors.blue);const momRows=rows.map(r=>Object.assign({},r,{selected_mom_sales:prev?((Number(r[`total_retail_sales_${month}`])||0)-(Number(r[`total_retail_sales_${prev}`])||0)):null})).filter(r=>r.selected_mom_sales!=null);bars('momChart',momRows.slice().sort((a,b)=>(b.selected_mom_sales||0)-(a.selected_mom_sales||0)).slice(0,10),'selected_mom_sales',colors.green);scatter();bars('ntbChart',rows.slice().sort((a,b)=>(b[`ntb_sales_${month}`]||0)-(a[`ntb_sales_${month}`]||0)).slice(0,10),`ntb_sales_${month}`,colors.teal);bars('haloChart',rows.slice().sort((a,b)=>(b[`halo_sales_${month}`]||0)-(a[`halo_sales_${month}`]||0)).slice(0,10),`halo_sales_${month}`,colors.purple);const valueRows=rows.filter(r=>(Number(r[`unique_customers_${month}`])||0)>0&&(Number(r[`sales_per_unique_customer_${month}`])||0)>0);valueBars('customerValueChart',valueRows.slice().sort((a,b)=>(b[`sales_per_unique_customer_${month}`]||0)-(a[`sales_per_unique_customer_${month}`]||0)).slice(0,10),`sales_per_unique_customer_${month}`,colors.amber,month);combo();monthlyTrend();riskMatrix();quarterlyCharts();renderCrossSell()}
function render(){kpis();tables();charts()}setupControls();setupTabs();cleanup();['monthFilter','searchBox','monthlyTrendMetric'].forEach(id=>$(id).addEventListener('input',render));addEventListener('resize',()=>{clearTimeout(window.t);window.t=setTimeout(charts,120)});render();
"""

    month_options = "".join(f'<option value="{m}">{month_display(m)}</option>' for m in months)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ASIN Economics Dashboard</title><style>{css}</style></head>
<body><header><div class="header-inner"><h1>ASIN Economics Dashboard</h1><p class="subtitle">Monthly performance, quarterly trends, retention and attributed product flow intelligence</p></div></header>
<main><nav class="tabs" aria-label="Dashboard tabs"><button class="tab-btn active" data-tab="monthlyTab" type="button">Monthly Performance</button><button class="tab-btn" data-tab="quarterlyTab" type="button">Quarterly Analysis</button><button class="tab-btn" data-tab="crossSellTab" type="button">Cross-Sell Analysis</button></nav><div id="monthlyTab" class="tab-panel active"><section class="controls"><div class="control"><label for="searchBox">Search ASIN or product</label><input id="searchBox" type="search" placeholder="Type an ASIN or product name"></div><div class="control"><label for="monthFilter">KPI month</label><select id="monthFilter">{month_options}</select></div></section>
<section class="kpis"><div class="card"><div class="kpi-label">Total sales</div><div id="kpiSales" class="kpi-value"></div><div id="kpiSalesSub" class="kpi-sub"></div></div><div class="card"><div class="kpi-label">Ad spend</div><div id="kpiSpend" class="kpi-value"></div><div class="kpi-sub">Sponsored + DSP spend</div></div><div class="card"><div class="kpi-label">TACOS</div><div id="kpiTacos" class="kpi-value"></div><div class="kpi-sub">Spend / total sales</div></div><div class="card"><div class="kpi-label">Ad-attributed sales</div><div id="kpiAdSales" class="kpi-value"></div><div class="kpi-sub">Direct ad sales</div></div><div class="card"><div class="kpi-label">Organic sales</div><div id="kpiOrganic" class="kpi-value"></div><div class="kpi-sub">Total minus ad-attributed sales</div></div><div class="card"><div class="kpi-label">Unique customers</div><div id="kpiCustomers" class="kpi-value"></div><div class="kpi-sub">Summed across ASIN rows</div></div><div class="card"><div class="kpi-label">Halo sales</div><div id="kpiHalo" class="kpi-value"></div><div class="kpi-sub"><span id="kpiAsins"></span> active ASINs in month</div></div><div class="card"><div class="kpi-label">YTD TACOS</div><div id="kpiYtdTacos" class="kpi-value"></div><div class="kpi-sub">Blended spend / sales</div></div></section>
<section class="grid"><div class="section"><h2 id="topSalesTitle">Top ASINs By Sales</h2><svg id="topSalesChart" class="chart"></svg></div><div class="section"><h2 id="momTitle">MoM Sales Growth</h2><svg id="momChart" class="chart"></svg></div><div class="section"><div class="section-head"><h2 id="scatterTitle">TACOS Vs. Sales</h2></div><svg id="scatterChart" class="chart"></svg><p class="note">Each dot is an ASIN. Higher/right means higher TACOS and sales; colors indicate action group.</p></div><div class="section"><h2 id="ntbTitle">NTB Contribution</h2><svg id="ntbChart" class="chart"></svg></div><div class="section"><h2 id="haloTitle">Halo Sales Opportunity</h2><svg id="haloChart" class="chart"></svg></div><div class="section"><h2 id="customerValueTitle">Customer Value By ASIN</h2><svg id="customerValueChart" class="chart"></svg></div><div class="section wide"><h2>Sales Mix And Ad Spend By Month</h2><svg id="salesSpendChart" class="chart"></svg><div class="legend"><span style="--swatch:var(--blue)">Ad-attributed sales</span><span style="--swatch:var(--sky)">Organic sales</span><span style="--swatch:var(--amber)">Ad spend</span></div></div><div class="section wide"><div class="section-head"><h2 id="monthlyTrendTitle">Monthly Trend</h2><select id="monthlyTrendMetric" class="mini-select"><option value="ad_spend">Ad spend trend</option><option value="tacos">TACOS trend</option><option value="unique_customers">Unique customers</option><option value="ntb_sales">Monthly NTB sales</option></select></div><svg id="monthlyTrendChart" class="chart"></svg><p id="monthlyTrendNote" class="note"></p></div>
<div class="section wide"><h2>ASIN-Level MoM Summary <span id="rowCount" class="note"></span></h2><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Action group</th><th>Prev sales</th><th>Latest sales</th><th>Total Days of Supply (including units from open shipments)</th><th>Days of Supply at Amazon Fulfillment Network</th><th>Sales change</th><th>Sales %</th><th>Latest spend</th><th>Latest TACOS</th><th>Latest NTB rate</th><th>Latest halo</th></tr></thead><tbody id="summaryBody"></tbody></table></div></div>
<div class="section"><h2>Action Group Summary</h2><div class="table-wrap"><table><thead><tr><th>Group</th><th>Criteria</th><th>ASINs</th><th>Latest sales</th><th>Latest spend</th><th>TACOS</th></tr></thead><tbody id="actionBody"></tbody></table></div></div><div class="section"><h2>Cleanup Audit</h2><div class="table-wrap"><table><thead><tr><th>Folder</th><th>File</th><th>Window</th><th>Type</th><th>Original</th><th>Removed</th><th>Remaining</th><th>Unique ASINs</th></tr></thead><tbody id="cleanupBody"></tbody></table></div></div>
<div class="section wide"><h2>Retention Risk Matrix</h2><svg id="retentionRiskChart" class="chart"></svg><p class="note">Latest/YTD sales vs. churn rate. Quadrants identify retention risk.</p></div>

<div class="section wide"><h2>Yearly Risk Segments</h2><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Latest sales</th><th>YTD sales</th><th>Churn</th><th>Repeat purchase</th><th>Avg sales/customer</th><th>Segment</th><th>Recommended action</th></tr></thead><tbody id="riskBody"></tbody></table></div></div><div class="section wide"><h2>Historical Only ASINs</h2><p class="note">ASINs found in quarterly or yearly context but not in the current monthly summary.</p><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Source context</th><th>SNS growth</th><th>Repeat purchase</th><th>Churn</th><th>Avg sales/customer</th></tr></thead><tbody id="historicalBody"></tbody></table></div></div></section></div>
<div id="quarterlyTab" class="tab-panel"><section class="grid"><div class="section wide compact"><h2>Quarterly Analysis</h2><p id="qSource" class="note"></p></div><div class="section wide"><h2>SnS Analysis</h2><section class="kpis"><div class="card"><div class="kpi-label">Last 90d SnS sales</div><div id="qSales" class="kpi-value"></div></div><div class="card"><div class="kpi-label">New SnS subscribers</div><div id="qSubscribers" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Avg SnS growth</div><div id="qSnsGrowth" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Avg subscriber growth</div><div id="qSubscriberGrowth" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Growth products</div><div id="qGrowthCount" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Declining products</div><div id="qDecliningCount" class="kpi-value"></div></div></section></div><div class="section wide"><h2>Repeat Purchase Analysis</h2><p class="note">Repeat purchase rate is shown with buyer counts so small samples do not look stronger than they are.</p><section class="kpis"><div class="card"><div class="kpi-label">Last 90d buyers</div><div id="rpBuyers" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Est. repeat customers</div><div id="rpCustomers" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Weighted repeat rate</div><div id="rpWeightedRate" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Avg repeat change</div><div id="rpAvgChange" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Improving repeat</div><div id="rpImproving" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Declining repeat</div><div id="rpDeclining" class="kpi-value"></div></div></section></div><div class="section"><h2>Top 10 Last 90d SnS Sales</h2><svg id="qTopSalesChart" class="chart"></svg></div><div class="section"><h2>Top 10 Repeat Purchase Rate</h2><svg id="rpTopRepeatChart" class="chart"></svg></div><div class="section wide"><h2>SNS Top Performing Product</h2><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Last 90d SnS sales</th><th>SnS sales growth</th><th>New subscribers</th><th>Subscriber growth</th><th>Repeat order rate</th></tr></thead><tbody id="qTopBody"></tbody></table></div></div><div class="section half"><h2>Growth Products</h2><p class="note">Products with positive SnS sales growth that may deserve more support.</p><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Last 90d SnS sales</th><th>SnS sales growth</th><th>Subscriber growth</th><th>Repeat buyer change</th></tr></thead><tbody id="qGrowthBody"></tbody></table></div></div><div class="section half"><h2>Declining Products</h2><p class="note">Products with sales or subscriber drops. Check ads, pricing, inventory, coupon status, and listing health.</p><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Last 90d SnS sales</th><th>SnS sales growth</th><th>Subscriber growth</th><th>Repeat buyer change</th></tr></thead><tbody id="qDecliningBody"></tbody></table></div></div><div class="section wide"><h2>Top Repeat Purchase Products</h2><p class="note">Ranked by estimated repeat customers first, then repeat purchase rate.</p><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Last 90d buyers</th><th>Est. repeat customers</th><th>Repeat purchase rate</th><th>Repeat rate change</th><th>Last 90d SnS sales</th></tr></thead><tbody id="rpTopBody"></tbody></table></div></div><div class="section wide"><h2>High Rate, Low Customer Base</h2><p class="note">These products have strong repeat rates but small buyer counts, so treat the rate carefully.</p><div class="table-wrap"><table><thead><tr><th>ASIN / Product</th><th>Last 90d buyers</th><th>Est. repeat customers</th><th>Repeat purchase rate</th><th>Repeat rate change</th><th>Last 90d SnS sales</th></tr></thead><tbody id="rpLowBaseBody"></tbody></table></div></div></section></div>

<div id="crossSellTab" class="tab-panel"><section class="grid"><div class="section wide compact"><h2>Cross-Sell Analysis</h2><p id="csSource" class="note"></p><p class="note">Campaign results are directional and product flows are attributed purchase flows, not guaranteed same-order baskets.</p></div><div class="section wide"><h2>Traffic Drivers</h2><p class="note">Advertised ASINs ranked by visible cross-sell sales. Pair customer counts are not summed as unique customers.</p><div class="cs-traffic-grid"><svg id="csTrafficChart" class="chart"></svg><div class="table-wrap cs-traffic-wrap"><table class="cs-traffic-table"><thead><tr><th>Advertised Product</th><th>Same Product Sales</th><th>Cross-sell Sales</th><th>Cross-sell %</th><th>Top Purchased Product</th></tr></thead><tbody id="csTrafficBody"></tbody></table></div></div></div><div class="section wide"><h2>Selected-ASIN Product and Campaign Flows</h2><section class="controls cs-controls"><div class="control"><label for="csAdvertisedSelect">Advertised ASIN</label><select id="csAdvertisedSelect"></select></div><div class="control"><label for="csCampaignSelect">Campaign</label><select id="csCampaignSelect"></select></div></section><section class="kpis cs-kpis"><div class="card"><div class="kpi-label">Cross-sell sales</div><div id="csFlowSales" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Same Product sales</div><div id="csSameSales" class="kpi-value"></div></div><div class="card"><div class="kpi-label">Pair customer count</div><div id="csFlowCustomers" class="kpi-value"></div><div class="kpi-sub">Not unique across product pairs</div></div><div class="card"><div class="kpi-label">Purchased ASINs</div><div id="csFlowBreadth" class="kpi-value"></div><div class="kpi-sub">Visible products</div></div></section><p id="csFlowNote" class="note"></p></div><div class="section wide"><h2>Top Attributed Product Flows</h2><div class="table-wrap cs-flow-wrap"><table><thead><tr><th>Purchased Product</th><th>Sales</th><th>Pair Customers</th><th>Units</th><th>Flow Share</th><th>Click Sales</th><th>View Sales</th></tr></thead><tbody id="csFlowBody"></tbody></table></div></div><div class="section wide"><h2>Campaign Performance for Selected ASIN</h2><div class="table-wrap"><table><thead><tr><th>Campaign</th><th>Cross-sell Sales</th><th>Attributed Sales</th><th>Cross-sell Share</th><th>Pair Customers</th><th>Click Sales</th><th>View Sales</th></tr></thead><tbody id="csCampaignBody"></tbody></table></div></div></section></div>
<footer><b>Sources:</b> cleaned monthly, quarterly, yearly, and days-of-supply CSV copies generated from local exports. Monthly metrics drive current operating views; quarterly analysis uses the latest dated quarterly CSV; days-of-supply uses {validation.get("days_supply_source", {}).get("source") or "no days-of-supply CSV"}. Generated at {payload["generatedAt"]}.</footer></main><div id="tooltip" class="tooltip"></div><script>window.DASHBOARD_DATA={data_json};</script><script>{js}</script></body></html>"""
    (MONTHLY / "monthly_dashboard.html").write_text(doc, encoding="utf-8")
    (ROOT / "Asin_Economics_dashboard.html").write_text(doc, encoding="utf-8")


def validate(monthly_cleanup_rows, context_cleanup_rows, joined, wide, quarterly, yearly, historical, days_supply, validation_base):
    blank_after = {}
    for row in monthly_cleanup_rows:
        path = MONTHLY_CLEANED / row["file"]
        df = pd.read_csv(path)
        asin = df["asin"].astype("string").str.strip()
        blank_after[row["file"]] = int((asin.isna() | (asin == "") | (asin.str.lower() == "nan")).sum())
    for name, path in {
        "quarterly_cleaned.csv": QUARTERLY_CLEANED / "quarterly_cleaned.csv",
        "yearly_cleaned.csv": YEARLY_CLEANED / "yearly_cleaned.csv",
    }.items():
        df = pd.read_csv(path)
        asin = df["asin"].astype("string").str.strip()
        blank_after[name] = int((asin.isna() | (asin == "") | (asin.str.lower() == "nan")).sum())

    latest = validation_base["latest_month"]
    sales_mix_ok = True
    for row in month_summary(joined):
        sales_mix_ok = sales_mix_ok and abs((row["ad_sales"] + row["organic_sales"]) - row["total_sales"]) < 0.01

    validation = {
        "cleaned_dir": str(MONTHLY_CLEANED),
        "dashboard": str(ROOT / "Asin_Economics_dashboard.html"),
        "monthly_dashboard": str(MONTHLY / "monthly_dashboard.html"),
        "blank_asins_after_cleaning": blank_after,
        "joined_rows": int(len(joined)),
        "joined_duplicate_asin_month_rows": int(joined.duplicated(["asin", "month"]).sum()),
        "source_kpi_reconciliation": month_summary(joined),
        "sales_mix_reconciles": bool(sales_mix_ok),
        "quarterly_overlap_current_monthly": int(len(set(quarterly["asin"]) & set(wide["asin"]))),
        "yearly_overlap_current_monthly": int(len(set(yearly["asin"]) & set(wide["asin"]))),
        "days_supply_source": days_supply.attrs.get("source_meta", {}),
        "days_supply_overlap_current_monthly": int(len(set(days_supply["asin"]) & set(wide["asin"]))),
        "historical_only_asins": int(len(historical)),
        "quarterly_source": quarterly.attrs.get("source_meta", {}),
        "latest_month": latest,
        **validation_base,
    }
    (MONTHLY_CLEANED / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def main():
    cleaned_frames, monthly_cleanup, monthly_cleanup_rows, months = read_and_clean_monthly()
    quarterly, yearly, context_cleanup_rows = clean_context_sources()
    cleanup_summary = pd.concat([monthly_cleanup, pd.DataFrame(context_cleanup_rows)], ignore_index=True)
    cleanup_summary.to_csv(MONTHLY_CLEANED / "cleanup_summary.csv", index=False)

    joined = build_joined(cleaned_frames, months)
    days_supply = load_days_of_supply()
    wide = build_summary(joined, months)
    wide = add_days_of_supply(wide, days_supply)
    full_health, historical = enrich_health(wide, quarterly, yearly, months[-1])
    validation_base = {"months": months, "latest_month": months[-1], "previous_month": months[-2] if len(months) > 1 else None}
    validation = validate(monthly_cleanup_rows, context_cleanup_rows, joined, wide, quarterly, yearly, historical, days_supply, validation_base)
    build_html(wide, full_health, historical, cleanup_summary, joined, months, validation, quarterly)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()































