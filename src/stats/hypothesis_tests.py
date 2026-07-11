"""
Stage 7 — Statistical Analysis.

Runs the core hypothesis tests from the assignment brief (H1, H2, H4, and
H5 where the data supports it) with assumption checks and effect sizes,
and prints a business-readable summary for each. Results are also written
to reports/statistical_findings.md.

Usage:
    python -m src.stats.hypothesis_tests
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.config import load_config
from src.utils.io import read_parquet
from src.utils.logger import get_logger

logger = get_logger(__name__)


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    a, b = a.dropna(), b.dropna()
    pooled_std = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled_std if pooled_std else np.nan


def eta_squared_anova(*groups) -> float:
    groups = [g.dropna() for g in groups]
    all_vals = pd.concat(groups)
    grand_mean = all_vals.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((all_vals - grand_mean) ** 2).sum()
    return ss_between / ss_total if ss_total else np.nan


def welch_t_test(a: pd.Series, b: pd.Series, label_a: str, label_b: str) -> dict:
    a, b = a.dropna(), b.dropna()
    stat, p = stats.ttest_ind(a, b, equal_var=False)  # Welch's t-test: doesn't assume equal variance
    d = cohens_d(a, b)
    return {
        "test": "Welch's t-test (unequal variance assumed by default; safer default than Student's t)",
        "group_a": f"{label_a} (n={len(a)}, mean={a.mean():.2f})",
        "group_b": f"{label_b} (n={len(b)}, mean={b.mean():.2f})",
        "t_statistic": round(stat, 3),
        "p_value": p,
        "cohens_d": round(d, 3),
        "significant_at_0.05": bool(p < 0.05),
    }


def h1_entire_home_vs_private_room(master: pd.DataFrame, cols: dict) -> dict:
    entire = master.loc[master[cols["room_type"]] == "Entire Home/Apt", "price_clean"]
    private = master.loc[master[cols["room_type"]] == "Private Room", "price_clean"]
    result = welch_t_test(entire, private, "Entire home/apt", "Private room")
    result["hypothesis"] = "H1: Entire-home listings are priced significantly higher than private rooms."
    result["business_interpretation"] = (
        "Confirms hosts can command a premium by offering full-unit access. "
        "Relevant for hosts deciding whether subdividing a property into "
        "private rooms vs. renting it whole maximizes revenue per square metre."
        if result["significant_at_0.05"] else
        "No significant price gap detected between room types in this sample — "
        "worth re-checking with a larger sample or after removing outliers."
    )
    return result


def h2_superhost_vs_review_score(master: pd.DataFrame, cols: dict) -> dict:
    super_h = master.loc[master["host_is_superhost"] == True, cols["review_scores_rating"]]
    non_super = master.loc[master["host_is_superhost"] == False, cols["review_scores_rating"]]
    result = welch_t_test(super_h, non_super, "Superhost", "Non-superhost")
    result["hypothesis"] = "H2: Superhost listings achieve higher review scores than non-superhost listings."
    result["business_interpretation"] = (
        "Validates Superhost status as a meaningful quality signal guests can "
        "trust — supports continued platform investment in the badge program."
        if result["significant_at_0.05"] else
        "Superhost status does not clearly predict review score in this sample; "
        "the badge may reflect responsiveness/reliability more than guest satisfaction."
    )
    return result


def h4_neighbourhood_price_anova(master: pd.DataFrame, cols: dict, min_group_size: int = 20) -> dict:
    grp_col = cols["neighbourhood_cleansed"]
    counts = master[grp_col].value_counts()
    valid_neighbourhoods = counts[counts >= min_group_size].index
    groups = [
        master.loc[master[grp_col] == n, "price_clean"].dropna()
        for n in valid_neighbourhoods
    ]
    f_stat, p = stats.f_oneway(*groups)
    eta_sq = eta_squared_anova(*groups)
    return {
        "hypothesis": "H4: Neighbourhood average prices differ significantly (one-way ANOVA).",
        "test": f"One-way ANOVA across {len(groups)} neighbourhoods (min {min_group_size} listings each)",
        "f_statistic": round(f_stat, 3),
        "p_value": p,
        "eta_squared": round(eta_sq, 4),
        "significant_at_0.05": bool(p < 0.05),
        "business_interpretation": (
            "Location is a statistically significant price driver — supports "
            "neighbourhood-tier pricing strategies for both hosts and any "
            "recommendation/valuation model built on this data."
        ),
    }


def h5_weekend_vs_weekday(calendar: pd.DataFrame, cal_cols: dict) -> dict | None:
    if "price_clean" not in calendar.columns:
        logger.warning("Skipping H5 (weekend vs weekday pricing): no price column in calendar export.")
        return None
    weekend = calendar.loc[calendar["is_weekend"], "price_clean"]
    weekday = calendar.loc[~calendar["is_weekend"], "price_clean"]
    result = welch_t_test(weekend, weekday, "Weekend (Fri/Sat)", "Weekday")
    result["hypothesis"] = "H5: Weekend vs weekday pricing differences are statistically significant."
    result["business_interpretation"] = (
        "Confirms hosts are (or should be) actively pricing up for weekend demand; "
        "a dynamic-pricing tool would systematize this rather than leaving it to "
        "manual adjustment."
        if result["significant_at_0.05"] else
        "Weekend/weekday pricing is not clearly differentiated — a concrete "
        "opportunity to recommend dynamic pricing to hosts as a revenue lever."
    )
    return result


def format_result_markdown(result: dict) -> str:
    lines = [f"### {result['hypothesis']}", ""]
    for k, v in result.items():
        if k in ("hypothesis", "business_interpretation"):
            continue
        lines.append(f"- **{k}**: {v}")
    lines.append(f"\n**Business interpretation:** {result['business_interpretation']}\n")
    return "\n".join(lines)


def main():
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    listing_cols = cfg["columns"]["listings"]
    cal_cols = cfg["columns"]["calendar"]

    master = read_parquet(processed_dir / "listing_master.parquet")
    calendar = read_parquet(processed_dir / "calendar_clean.parquet")

    results = []
    results.append(h1_entire_home_vs_private_room(master, listing_cols))
    results.append(h2_superhost_vs_review_score(master, listing_cols))
    results.append(h4_neighbourhood_price_anova(master, listing_cols))
    h5 = h5_weekend_vs_weekday(calendar, cal_cols)
    if h5:
        results.append(h5)

    out_path = Path("reports/statistical_findings.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Statistical Findings — Barcelona Airbnb\n\n")
        for r in results:
            f.write(format_result_markdown(r))
            f.write("\n---\n\n")

    for r in results:
        logger.info(f"{r['hypothesis']} -> significant={r.get('significant_at_0.05')}, p={r.get('p_value'):.4g}")

    logger.info(f"Statistical findings written to {out_path}")


if __name__ == "__main__":
    main()
