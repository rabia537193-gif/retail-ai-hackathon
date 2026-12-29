"""Task 1: Data loading, cleaning, feature engineering, and EDA utilities.

Designed for the Hackathon retail dataset:
- Hackathon/orders.csv
- Hackathon/products.csv
- Hackathon/reviews.csv
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "Hackathon"


@dataclass
class CleaningReport:
    """Audit trail of every data-quality action taken during pipeline execution."""

    raw_orders_rows: int = 0
    clean_orders_rows: int = 0
    duplicate_order_rows_removed: int = 0
    duplicate_order_ids_removed: int = 0
    invalid_dates_removed: int = 0
    invalid_units_removed: int = 0
    invalid_discounts_fixed: int = 0
    orphan_product_ids_removed: int = 0
    raw_products_rows: int = 0
    clean_products_rows: int = 0
    raw_reviews_rows: int = 0
    clean_reviews_rows: int = 0
    duplicate_reviews_removed: int = 0
    empty_reviews_removed: int = 0
    orphan_reviews_removed: int = 0
    missing_values_before: dict[str, int] = field(default_factory=dict)
    date_range: tuple[str, str] = ("", "")
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_orders_rows": self.raw_orders_rows,
            "clean_orders_rows": self.clean_orders_rows,
            "duplicate_order_rows_removed": self.duplicate_order_rows_removed,
            "duplicate_order_ids_removed": self.duplicate_order_ids_removed,
            "invalid_dates_removed": self.invalid_dates_removed,
            "invalid_units_removed": self.invalid_units_removed,
            "invalid_discounts_fixed": self.invalid_discounts_fixed,
            "orphan_product_ids_removed": self.orphan_product_ids_removed,
            "raw_products_rows": self.raw_products_rows,
            "clean_products_rows": self.clean_products_rows,
            "raw_reviews_rows": self.raw_reviews_rows,
            "clean_reviews_rows": self.clean_reviews_rows,
            "duplicate_reviews_removed": self.duplicate_reviews_removed,
            "empty_reviews_removed": self.empty_reviews_removed,
            "orphan_reviews_removed": self.orphan_reviews_removed,
            "missing_values_before": self.missing_values_before,
            "date_range": self.date_range,
            "notes": self.notes,
        }


@dataclass
class RetailDataBundle:
    """Cleaned, enriched dataset bundle shared by the dashboard and agents."""

    orders: pd.DataFrame
    products: pd.DataFrame
    reviews: pd.DataFrame
    cleaning_report: CleaningReport


def _clean_text_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)


def load_raw_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw CSV files from the Hackathon directory."""
    base = Path(data_dir)
    orders_path = base / "orders.csv"
    products_path = base / "products.csv"
    reviews_path = base / "reviews.csv"

    for path in (orders_path, products_path, reviews_path):
        if not path.exists():
            raise FileNotFoundError(f"Required dataset file not found: {path}")

    return (
        pd.read_csv(orders_path),
        pd.read_csv(products_path),
        pd.read_csv(reviews_path),
    )


def clean_and_enrich_data(
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> RetailDataBundle:
    """Run full cleaning, validation, deduplication, and feature engineering."""
    raw_orders, raw_products, raw_reviews = load_raw_data(data_dir)
    report = CleaningReport(
        raw_orders_rows=len(raw_orders),
        raw_products_rows=len(raw_products),
        raw_reviews_rows=len(raw_reviews),
        missing_values_before={
            "orders_nulls": int(raw_orders.isna().sum().sum()),
            "products_nulls": int(raw_products.isna().sum().sum()),
            "reviews_nulls": int(raw_reviews.isna().sum().sum()),
        },
    )

    # --- Products ---
    products = raw_products.copy()
    products.columns = [c.strip().lower() for c in products.columns]
    products["product_id"] = pd.to_numeric(products["product_id"], errors="coerce")
    products["price_pkr"] = pd.to_numeric(products["price_pkr"], errors="coerce")
    products["product_name"] = _clean_text_series(products["product_name"])
    products["category"] = _clean_text_series(products["category"])
    products = products.dropna(subset=["product_id", "price_pkr"]).copy()
    products["product_id"] = products["product_id"].astype(int)
    products = products.drop_duplicates(subset=["product_id"], keep="first").reset_index(
        drop=True
    )
    # Attach warranty metadata from Product_Catalog.txt policy
    products["warranty_months"] = np.where(products["category"] == "Audio", 6, 12)
    report.clean_products_rows = len(products)

    # --- Orders ---
    orders = raw_orders.copy()
    orders.columns = [c.strip().lower() for c in orders.columns]
    orders["city"] = _clean_text_series(orders["city"]).str.title()
    orders["channel"] = _clean_text_series(orders["channel"]).str.title()
    orders["status"] = _clean_text_series(orders["status"]).str.title()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["order_id"] = pd.to_numeric(orders["order_id"], errors="coerce")
    orders["product_id"] = pd.to_numeric(orders["product_id"], errors="coerce")
    orders["units"] = pd.to_numeric(orders["units"], errors="coerce")
    orders["discount_pct"] = pd.to_numeric(orders["discount_pct"], errors="coerce")

    # Remove exact duplicates
    before_exact = len(orders)
    orders = orders.drop_duplicates(keep="first")
    report.duplicate_order_rows_removed = before_exact - len(orders)

    # Remove duplicate order_ids (keep first chronological / seen record)
    before_id = len(orders)
    orders = orders.drop_duplicates(subset=["order_id"], keep="first")
    report.duplicate_order_ids_removed = before_id - len(orders)

    # Validate dates
    before_dates = len(orders)
    orders = orders.dropna(subset=["order_id", "order_date", "product_id"])
    report.invalid_dates_removed = before_dates - len(orders)

    # Validate units > 0
    before_units = len(orders)
    orders = orders[orders["units"].notna() & (orders["units"] > 0)].copy()
    report.invalid_units_removed = before_units - len(orders)

    # Clip discount_pct into [0, 100]
    invalid_disc_mask = (
        orders["discount_pct"].isna()
        | (orders["discount_pct"] < 0)
        | (orders["discount_pct"] > 100)
    )
    report.invalid_discounts_fixed = int(invalid_disc_mask.sum())
    orders["discount_pct"] = orders["discount_pct"].fillna(0).clip(0, 100)

    orders["order_id"] = orders["order_id"].astype(int)
    orders["product_id"] = orders["product_id"].astype(int)
    orders["units"] = orders["units"].astype(int)

    # Enforce referential integrity against products
    before_prod = len(orders)
    orders = orders[orders["product_id"].isin(products["product_id"])].copy()
    report.orphan_product_ids_removed = before_prod - len(orders)

    # Enrich with product master data
    orders = orders.merge(
        products[["product_id", "product_name", "category", "price_pkr", "warranty_months"]],
        on="product_id",
        how="left",
    )

    # Revenue calculations (after discount!)
    orders["gross_revenue_pkr"] = (orders["units"] * orders["price_pkr"]).astype(float)
    orders["discount_amount_pkr"] = (
        orders["gross_revenue_pkr"] * (orders["discount_pct"] / 100.0)
    ).round(2)
    orders["net_revenue_pkr"] = (
        orders["gross_revenue_pkr"] - orders["discount_amount_pkr"]
    ).round(2)
    orders["effective_unit_price_pkr"] = (
        orders["price_pkr"] * (1.0 - orders["discount_pct"] / 100.0)
    ).round(2)

    # Status flags
    orders["is_completed"] = orders["status"] == "Completed"
    orders["is_returned"] = orders["status"] == "Returned"
    orders["is_cancelled"] = orders["status"] == "Cancelled"
    orders["realized_revenue_pkr"] = np.where(
        orders["is_completed"], orders["net_revenue_pkr"], 0.0
    )

    # Time features
    orders["order_month"] = orders["order_date"].dt.to_period("M").astype(str)
    orders["order_month_label"] = orders["order_date"].dt.strftime("%b %Y")
    orders["order_dayofweek"] = orders["order_date"].dt.day_name()
    orders = orders.sort_values("order_date").reset_index(drop=True)

    report.clean_orders_rows = len(orders)
    if not orders.empty:
        report.date_range = (
            orders["order_date"].min().strftime("%Y-%m-%d"),
            orders["order_date"].max().strftime("%Y-%m-%d"),
        )

    # --- Reviews ---
    reviews = raw_reviews.copy()
    reviews.columns = [c.strip().lower() for c in reviews.columns]
    reviews["review_id"] = pd.to_numeric(reviews["review_id"], errors="coerce")
    reviews["order_id"] = pd.to_numeric(reviews["order_id"], errors="coerce")
    reviews["review_text"] = _clean_text_series(reviews["review_text"])

    before_rev_empty = len(reviews)
    reviews = reviews.dropna(subset=["review_id", "order_id"])
    reviews = reviews[reviews["review_text"].str.len() > 0].copy()
    report.empty_reviews_removed = before_rev_empty - len(reviews)

    before_rev_dup = len(reviews)
    reviews = reviews.drop_duplicates(subset=["review_id"], keep="first")
    report.duplicate_reviews_removed = before_rev_dup - len(reviews)

    reviews["review_id"] = reviews["review_id"].astype(int)
    reviews["order_id"] = reviews["order_id"].astype(int)

    before_rev_orphan = len(reviews)
    reviews = reviews[reviews["order_id"].isin(orders["order_id"])].copy()
    report.orphan_reviews_removed = before_rev_orphan - len(reviews)
    reviews = reviews.reset_index(drop=True)
    report.clean_reviews_rows = len(reviews)

    # Human-readable audit notes
    if report.duplicate_order_rows_removed > 0:
        report.notes.append(
            f"Removed {report.duplicate_order_rows_removed} exact duplicate order row(s) "
            f"({report.raw_orders_rows:,} -> {report.clean_orders_rows:,} clean orders)."
        )
    if report.duplicate_order_ids_removed > 0:
        report.notes.append(
            f"Removed {report.duplicate_order_ids_removed} conflicting duplicate order_id(s)."
        )
    if report.invalid_dates_removed > 0:
        report.notes.append(f"Removed {report.invalid_dates_removed} order(s) with invalid dates.")
    if report.orphan_reviews_removed > 0:
        report.notes.append(
            f"Removed {report.orphan_reviews_removed} review(s) referencing non-existent orders."
        )
    report.notes.append(
        "Verified 100% referential integrity between orders, products, and reviews."
    )
    report.notes.append(
        "Engineered gross_revenue_pkr, discount_amount_pkr, net_revenue_pkr (after discount), "
        "realized_revenue_pkr (Completed orders only), and warranty_months (6m Audio / 12m others)."
    )

    return RetailDataBundle(
        orders=orders,
        products=products,
        reviews=reviews,
        cleaning_report=report,
    )


def filter_orders(
    orders: pd.DataFrame,
    cities: list[str] | None = None,
    categories: list[str] | None = None,
    channels: list[str] | None = None,
    statuses: list[str] | None = None,
    date_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Apply dashboard or agent filters safely to the enriched orders dataframe."""
    df = orders
    if cities:
        df = df[df["city"].isin(cities)]
    if categories:
        df = df[df["category"].isin(categories)]
    if channels:
        df = df[df["channel"].isin(channels)]
    if statuses:
        df = df[df["status"].isin(statuses)]
    if date_range and len(date_range) == 2:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        df = df[(df["order_date"] >= start) & (df["order_date"] <= end)]
    return df.copy()


def get_kpis(
    orders: pd.DataFrame,
    classified_reviews: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute headline executive KPIs for a given orders slice."""
    total_orders = len(orders)
    if total_orders == 0:
        return {
            "total_orders": 0,
            "total_units": 0,
            "gross_revenue_pkr": 0.0,
            "discount_amount_pkr": 0.0,
            "net_revenue_pkr": 0.0,
            "realized_revenue_pkr": 0.0,
            "avg_order_value_pkr": 0.0,
            "avg_discount_pct": 0.0,
            "completed_orders": 0,
            "returned_orders": 0,
            "cancelled_orders": 0,
            "completion_rate_pct": 0.0,
            "return_rate_pct": 0.0,
            "cancellation_rate_pct": 0.0,
            "total_reviews": 0,
            "defect_rate_pct": 0.0,
            "positive_rate_pct": 0.0,
            "negative_rate_pct": 0.0,
        }

    completed = int(orders["is_completed"].sum())
    returned = int(orders["is_returned"].sum())
    cancelled = int(orders["is_cancelled"].sum())
    net_rev = float(orders["net_revenue_pkr"].sum())
    gross_rev = float(orders["gross_revenue_pkr"].sum())
    discount_amt = float(orders["discount_amount_pkr"].sum())
    realized_rev = float(orders["realized_revenue_pkr"].sum())

    kpis = {
        "total_orders": total_orders,
        "total_units": int(orders["units"].sum()),
        "gross_revenue_pkr": round(gross_rev, 2),
        "discount_amount_pkr": round(discount_amt, 2),
        "net_revenue_pkr": round(net_rev, 2),
        "realized_revenue_pkr": round(realized_rev, 2),
        "avg_order_value_pkr": round(net_rev / total_orders, 2),
        "avg_discount_pct": round(float(orders["discount_pct"].mean()), 2),
        "weighted_discount_pct": round((discount_amt / gross_rev * 100.0) if gross_rev else 0.0, 2),
        "completed_orders": completed,
        "returned_orders": returned,
        "cancelled_orders": cancelled,
        "completion_rate_pct": round(completed / total_orders * 100.0, 2),
        "return_rate_pct": round(returned / total_orders * 100.0, 2),
        "cancellation_rate_pct": round(cancelled / total_orders * 100.0, 2),
        "total_reviews": 0,
        "defect_rate_pct": 0.0,
        "positive_rate_pct": 0.0,
        "negative_rate_pct": 0.0,
    }

    if classified_reviews is not None and not classified_reviews.empty:
        rev_slice = classified_reviews[
            classified_reviews["order_id"].isin(orders["order_id"])
        ]
        n_rev = len(rev_slice)
        kpis["total_reviews"] = n_rev
        if n_rev > 0 and "issue_category" in rev_slice.columns:
            defects = int((rev_slice["issue_category"] == "Product Defect").sum())
            positives = int((rev_slice["issue_category"] == "Positive Feedback").sum())
            kpis["defect_rate_pct"] = round(defects / n_rev * 100.0, 2)
            kpis["positive_rate_pct"] = round(positives / n_rev * 100.0, 2)
            kpis["negative_rate_pct"] = round((n_rev - positives) / n_rev * 100.0, 2)
            kpis["defect_order_rate_pct"] = round(defects / total_orders * 100.0, 2)

    return kpis


def _aggregate_orders(orders: pd.DataFrame, group_cols: str | list[str]) -> pd.DataFrame:
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    if orders.empty:
        return pd.DataFrame(columns=group_cols)

    agg = (
        orders.groupby(group_cols, as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("units", "sum"),
            gross_revenue_pkr=("gross_revenue_pkr", "sum"),
            discount_amount_pkr=("discount_amount_pkr", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
            realized_revenue_pkr=("realized_revenue_pkr", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
            completed_orders=("is_completed", "sum"),
            returned_orders=("is_returned", "sum"),
            cancelled_orders=("is_cancelled", "sum"),
        )
    )
    agg["aov_pkr"] = (agg["net_revenue_pkr"] / agg["orders"]).round(2)
    agg["return_rate_pct"] = (agg["returned_orders"] / agg["orders"] * 100.0).round(2)
    agg["cancellation_rate_pct"] = (agg["cancelled_orders"] / agg["orders"] * 100.0).round(2)
    agg["completion_rate_pct"] = (agg["completed_orders"] / agg["orders"] * 100.0).round(2)
    agg["avg_discount_pct"] = agg["avg_discount_pct"].round(2)
    agg["revenue_share_pct"] = (
        agg["net_revenue_pkr"] / agg["net_revenue_pkr"].sum() * 100.0
    ).round(2)
    return agg.sort_values("net_revenue_pkr", ascending=False).reset_index(drop=True)


def revenue_by_city(orders: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_orders(orders, "city")


def revenue_by_category(orders: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_orders(orders, "category")


def revenue_by_product(orders: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_orders(orders, ["product_id", "product_name", "category", "price_pkr"])


def revenue_by_channel(orders: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_orders(orders, "channel")


def monthly_trend(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty:
        return pd.DataFrame()
    df = _aggregate_orders(orders, ["order_month", "order_month_label"])
    return df.sort_values("order_month").reset_index(drop=True)


def discount_impact(orders: pd.DataFrame) -> pd.DataFrame:
    if orders.empty:
        return pd.DataFrame()
    df = _aggregate_orders(orders, "discount_pct")
    return df.sort_values("discount_pct").reset_index(drop=True)


def _defect_metrics(
    orders: pd.DataFrame,
    classified_reviews: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """Compute review-based defect rates & issue breakdowns alongside order volume."""
    if orders.empty or classified_reviews.empty:
        return pd.DataFrame()

    # Merge review classification with clean orders slice
    order_cols = ["order_id", *group_cols, "status", "net_revenue_pkr"]
    merged = classified_reviews[["review_id", "order_id", "issue_category"]].merge(
        orders[order_cols],
        on="order_id",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame()

    order_totals = (
        orders.groupby(group_cols, as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            returned_orders=("is_returned", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
        )
    )
    order_totals["return_rate_pct"] = (
        order_totals["returned_orders"] / order_totals["total_orders"] * 100.0
    ).round(2)

    piv = pd.crosstab(
        [merged[c] for c in group_cols],
        merged["issue_category"],
    ).reset_index()

    expected_cats = [
        "Product Defect",
        "Delivery Issue",
        "Billing Issue",
        "Fulfillment Issue",
        "Positive Feedback",
    ]
    for cat in expected_cats:
        if cat not in piv.columns:
            piv[cat] = 0

    result = order_totals.merge(piv, on=group_cols, how="left")
    for cat in expected_cats:
        result[cat] = result[cat].fillna(0).astype(int)

    result["total_reviews"] = result[expected_cats].sum(axis=1)
    result["negative_reviews"] = result["total_reviews"] - result["Positive Feedback"]
    result["defect_rate_of_reviews_pct"] = np.where(
        result["total_reviews"] > 0,
        (result["Product Defect"] / result["total_reviews"] * 100.0).round(2),
        0.0,
    )
    result["defect_rate_of_orders_pct"] = np.where(
        result["total_orders"] > 0,
        (result["Product Defect"] / result["total_orders"] * 100.0).round(2),
        0.0,
    )
    result["negative_rate_pct"] = np.where(
        result["total_reviews"] > 0,
        (result["negative_reviews"] / result["total_reviews"] * 100.0).round(2),
        0.0,
    )
    result["delivery_issue_rate_pct"] = np.where(
        result["total_reviews"] > 0,
        (result["Delivery Issue"] / result["total_reviews"] * 100.0).round(2),
        0.0,
    )
    return result.sort_values(
        ["defect_rate_of_reviews_pct", "Product Defect"], ascending=[False, False]
    ).reset_index(drop=True)


def defect_rates_by_product(
    orders: pd.DataFrame, classified_reviews: pd.DataFrame
) -> pd.DataFrame:
    return _defect_metrics(orders, classified_reviews, ["product_id", "product_name", "category"])


def defect_rates_by_category(
    orders: pd.DataFrame, classified_reviews: pd.DataFrame
) -> pd.DataFrame:
    return _defect_metrics(orders, classified_reviews, ["category"])


def issue_breakdown_by_city(
    orders: pd.DataFrame, classified_reviews: pd.DataFrame
) -> pd.DataFrame:
    return _defect_metrics(orders, classified_reviews, ["city"])


def issue_breakdown_by_channel(
    orders: pd.DataFrame, classified_reviews: pd.DataFrame
) -> pd.DataFrame:
    return _defect_metrics(orders, classified_reviews, ["channel"])


def format_pkr(value: float, compact: bool = False) -> str:
    """Format PKR currency values cleanly for UI cards and summaries."""
    if compact:
        abs_v = abs(value)
        if abs_v >= 1_000_000:
            return f"PKR {value / 1_000_000:,.2f}M"
        if abs_v >= 1_000:
            return f"PKR {value / 1_000:,.1f}K"
    return f"PKR {value:,.0f}"


def build_analyst_context(
    orders: pd.DataFrame,
    classified_reviews: pd.DataFrame | None = None,
    cleaning_report: CleaningReport | None = None,
) -> str:
    """Build a concise, strictly grounded numerical snapshot for LLM agents."""
    kpis = get_kpis(orders, classified_reviews)
    lines = [
        "### VERIFIED RETAIL METRICS SNAPSHOT (PKR)",
        f"- Clean orders: {kpis['total_orders']:,} | Units sold: {kpis['total_units']:,}",
        f"- Gross revenue: {format_pkr(kpis['gross_revenue_pkr'])} | Discounts: {format_pkr(kpis['discount_amount_pkr'])} ({kpis['avg_discount_pct']:.2f}% avg / {kpis.get('weighted_discount_pct', 0):.2f}% weighted)",
        f"- Net revenue (after discount): {format_pkr(kpis['net_revenue_pkr'])} | Realized (Completed only): {format_pkr(kpis['realized_revenue_pkr'])}",
        f"- Average Order Value (net): {format_pkr(kpis['avg_order_value_pkr'])}",
        f"- Status mix: Completed {kpis['completed_orders']:,} ({kpis['completion_rate_pct']:.2f}%), Returned {kpis['returned_orders']:,} ({kpis['return_rate_pct']:.2f}%), Cancelled {kpis['cancelled_orders']:,} ({kpis['cancellation_rate_pct']:.2f}%)",
    ]
    if cleaning_report:
        lines.append(
            f"- Data hygiene: {cleaning_report.raw_orders_rows:,} raw orders -> {cleaning_report.clean_orders_rows:,} clean "
            f"({cleaning_report.duplicate_order_rows_removed} exact duplicates removed), date range {cleaning_report.date_range[0]} to {cleaning_report.date_range[1]}"
        )

    by_city = revenue_by_city(orders)
    if not by_city.empty:
        lines.append("\n### REVENUE BY CITY (Net after discount)")
        for _, r in by_city.iterrows():
            lines.append(
                f"- {r['city']}: {format_pkr(r['net_revenue_pkr'])} ({r['revenue_share_pct']:.1f}%), "
                f"{int(r['orders'])} orders, return {r['return_rate_pct']:.2f}%, cancel {r['cancellation_rate_pct']:.2f}%, avg disc {r['avg_discount_pct']:.1f}%"
            )

    by_cat = revenue_by_category(orders)
    if not by_cat.empty:
        lines.append("\n### REVENUE BY CATEGORY (Net after discount)")
        for _, r in by_cat.iterrows():
            lines.append(
                f"- {r['category']}: {format_pkr(r['net_revenue_pkr'])} ({r['revenue_share_pct']:.1f}%), "
                f"{int(r['orders'])} orders, return {r['return_rate_pct']:.2f}%"
            )

    by_chan = revenue_by_channel(orders)
    if not by_chan.empty:
        lines.append("\n### REVENUE BY CHANNEL")
        for _, r in by_chan.iterrows():
            lines.append(
                f"- {r['channel']}: {format_pkr(r['net_revenue_pkr'])} ({r['revenue_share_pct']:.1f}%), "
                f"{int(r['orders'])} orders, return {r['return_rate_pct']:.2f}%"
            )

    by_prod = revenue_by_product(orders)
    if not by_prod.empty:
        lines.append("\n### REVENUE BY PRODUCT (Sorted by Net Revenue)")
        for _, r in by_prod.iterrows():
            lines.append(
                f"- {r['product_name']} ({r['category']}): {format_pkr(r['net_revenue_pkr'])}, "
                f"{int(r['orders'])} orders, {int(r['units'])} units, return {r['return_rate_pct']:.2f}%, avg disc {r['avg_discount_pct']:.1f}%"
            )

    monthly = monthly_trend(orders)
    if not monthly.empty:
        lines.append("\n### MONTHLY TREND")
        for _, r in monthly.iterrows():
            lines.append(
                f"- {r['order_month_label']}: {format_pkr(r['net_revenue_pkr'])}, {int(r['orders'])} orders, return {r['return_rate_pct']:.2f}%"
            )

    if classified_reviews is not None and not classified_reviews.empty:
        lines.append("\n### CLASSIFIED REVIEWS SUMMARY")
        rev_slice = classified_reviews[classified_reviews["order_id"].isin(orders["order_id"])]
        counts = rev_slice["issue_category"].value_counts()
        total_r = len(rev_slice)
        for cat, cnt in counts.items():
            lines.append(f"- {cat}: {cnt} ({cnt / total_r * 100:.1f}%)")

        prod_defects = defect_rates_by_product(orders, classified_reviews)
        if not prod_defects.empty:
            lines.append("\n### PRODUCT DEFECT RATES (Top to Bottom by % of Reviews)")
            for _, r in prod_defects.iterrows():
                lines.append(
                    f"- {r['product_name']} ({r['category']}): {int(r['Product Defect'])} defects / {int(r['total_reviews'])} reviews "
                    f"({r['defect_rate_of_reviews_pct']:.1f}% of reviews, {r['defect_rate_of_orders_pct']:.2f}% of orders), "
                    f"return rate {r['return_rate_pct']:.2f}%"
                )

        city_issues = issue_breakdown_by_city(orders, classified_reviews)
        if not city_issues.empty:
            lines.append("\n### ISSUES BY CITY")
            for _, r in city_issues.iterrows():
                lines.append(
                    f"- {r['city']}: {int(r['total_reviews'])} reviews | Defect {int(r['Product Defect'])}, "
                    f"Delivery {int(r['Delivery Issue'])} ({r['delivery_issue_rate_pct']:.1f}%), "
                    f"Billing {int(r['Billing Issue'])}, Fulfillment {int(r['Fulfillment Issue'])}, "
                    f"Positive {int(r['Positive Feedback'])}"
                )

    return "\n".join(lines)


if __name__ == "__main__":
    bundle = clean_and_enrich_data()
    print("Cleaning report:", bundle.cleaning_report.to_dict())
    print(build_analyst_context(bundle.orders, cleaning_report=bundle.cleaning_report))
