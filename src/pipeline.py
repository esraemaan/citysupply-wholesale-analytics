import sqlite3
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def run_pipeline():
    territories = pd.read_csv(RAW_DIR / "p129_territories.csv")
    distributors = pd.read_csv(RAW_DIR / "p129_distributors.csv")
    products = pd.read_csv(RAW_DIR / "p129_products.csv")
    orders = pd.read_csv(RAW_DIR / "p129_orders.csv")
    order_lines = pd.read_csv(RAW_DIR / "p129_order_lines.csv")

    # 1. Validate primary keys and missing values
    assert orders["order_id"].is_unique, "Duplicate order_id found"
    assert orders.isna().sum().sum() == 0, "Unexpected nulls in orders"

    # 2. Clean orders dates and flag late payments
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    orders["order_month"] = orders["order_date"].dt.to_period("M").astype(str)
    orders["is_late_payment"] = (orders["payment_delay_days"] > 0).astype(int)

    # 3. Filter zero-quantity lines and compute return-adjusted net revenue & cost
    clean_lines = order_lines[order_lines["quantity"] > 0].copy()
    clean_lines = clean_lines.merge(products[["product_id", "category", "unit_cost_inr"]], on="product_id", how="left")
    clean_lines["net_qty"] = clean_lines["quantity"] - clean_lines["returned_qty"]
    clean_lines["net_revenue_inr"] = clean_lines["line_value_inr"] * (clean_lines["net_qty"] / clean_lines["quantity"])
    clean_lines["net_cost_inr"] = clean_lines["net_qty"] * clean_lines["unit_cost_inr"]

    # 4. Aggregate order-level totals and build territory performance table
    order_totals = clean_lines.groupby("order_id", as_index=False).agg(
        total_lines=("line_id", "count"),
        net_units=("net_qty", "sum"),
        net_revenue_inr=("net_revenue_inr", "sum"),
        net_cost_inr=("net_cost_inr", "sum"),
    )
    orders_enriched = orders.merge(order_totals, on="order_id", how="inner")

    dist_summary = distributors.groupby("territory_id", as_index=False).agg(
        total_distributors=("distributor_id", "count"),
        churned_distributors=("churned", "sum"),
    )
    dist_summary["churn_rate_pct"] = (dist_summary["churned_distributors"] / dist_summary["total_distributors"] * 100).round(2)

    terr_orders = orders_enriched.groupby("territory_id", as_index=False).agg(
        total_orders=("order_id", "count"),
        net_revenue_inr=("net_revenue_inr", "sum"),
        net_cost_inr=("net_cost_inr", "sum"),
        avg_payment_delay_days=("payment_delay_days", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    )
    territory_perf = territories.merge(dist_summary, on="territory_id").merge(terr_orders, on="territory_id")
    territory_perf["gross_margin_pct"] = ((territory_perf["net_revenue_inr"] - territory_perf["net_cost_inr"]) / territory_perf["net_revenue_inr"] * 100).round(2)

    # 5. Export cleaned outputs and SQLite database
    orders_enriched.to_csv(PROCESSED_DIR / "orders_clean.csv", index=False)
    clean_lines.to_csv(PROCESSED_DIR / "order_lines_clean.csv", index=False)
    territory_perf.to_csv(PROCESSED_DIR / "territory_performance.csv", index=False)

    with sqlite3.connect(PROCESSED_DIR / "citysupply.db") as conn:
        territories.to_sql("territories", conn, if_exists="replace", index=False)
        distributors.to_sql("distributors", conn, if_exists="replace", index=False)
        products.to_sql("products", conn, if_exists="replace", index=False)
        orders_enriched.to_sql("orders_clean", conn, if_exists="replace", index=False)
        clean_lines.to_sql("order_lines_clean", conn, if_exists="replace", index=False)
        territory_perf.to_sql("territory_performance", conn, if_exists="replace", index=False)

    print("Pipeline complete. Territory summary saved to data/processed/territory_performance.csv")

if __name__ == "__main__":
    run_pipeline()
