"""Exploratory data analysis report generation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import EDA_REPORT_PATH, REPORTS_DIR, ensure_directories
from src.data_preprocessing import clean_data, load_data


def _save_histogram(df: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 5))
    plt.hist(df["price"] / 1_000_000, bins=45, color="#2f7dbd", edgecolor="white")
    plt.title("Price distribution")
    plt.xlabel("Price, million RUB")
    plt.ylabel("Objects")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "price_distribution.png", dpi=140)
    plt.close()


def _save_area_price_scatter(df: pd.DataFrame) -> None:
    sample = df.sample(min(len(df), 1500), random_state=42)
    plt.figure(figsize=(9, 5))
    plt.scatter(sample["total_area"], sample["price"] / 1_000_000, alpha=0.35, color="#2a9d8f")
    plt.title("Price by total area")
    plt.xlabel("Total area, sqm")
    plt.ylabel("Price, million RUB")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "price_by_area.png", dpi=140)
    plt.close()


def _save_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, filename: str) -> None:
    plt.figure(figsize=(10, 5))
    series.plot(kind="bar", color="#6956a5")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / filename, dpi=140)
    plt.close()


def generate_eda_report() -> None:
    """Create markdown EDA summary and several charts in the reports directory."""
    ensure_directories()
    df = clean_data(load_data())
    df = df.assign(price_per_sqm=df["price"] / df["total_area"])

    _save_histogram(df)
    _save_area_price_scatter(df)
    _save_bar(df.groupby("city")["price"].mean().sort_values() / 1_000_000, "Average price by city", "City", "Million RUB", "avg_price_by_city.png")
    _save_bar(df.groupby("rooms")["price"].mean().sort_index() / 1_000_000, "Average price by rooms", "Rooms", "Million RUB", "avg_price_by_rooms.png")
    district_price = df.groupby("district")["price_per_sqm"].mean().sort_values(ascending=False).head(12)
    _save_bar(district_price / 1000, "Top districts by price per sqm", "District", "Thousand RUB / sqm", "price_per_sqm_by_district.png")

    lines = [
        "# EDA summary",
        "",
        "Dataset is synthetic and intended for educational demonstration.",
        "",
        f"- Rows after cleaning: {len(df):,}",
        f"- Columns: {len(df.columns)}",
        f"- Average price: {df['price'].mean():,.0f} RUB",
        f"- Median price: {df['price'].median():,.0f} RUB",
        f"- Average price per sqm: {df['price_per_sqm'].mean():,.0f} RUB",
        "",
        "## Numeric statistics",
        "",
        df.describe().round(2).to_markdown(),
        "",
        "## Grouped statistics",
    ]

    for column in ["city", "district", "property_type", "rooms", "renovation"]:
        grouped = (
            df.groupby(column)
            .agg(objects=("price", "size"), avg_price=("price", "mean"), median_price=("price", "median"), avg_price_per_sqm=("price_per_sqm", "mean"))
            .sort_values("avg_price", ascending=False)
            .round(0)
        )
        lines.extend(["", f"### By {column}", "", grouped.to_markdown()])

    lines.extend(
        [
            "",
            "## Saved charts",
            "",
            "- `price_distribution.png`",
            "- `price_by_area.png`",
            "- `avg_price_by_city.png`",
            "- `avg_price_by_rooms.png`",
            "- `price_per_sqm_by_district.png`",
        ]
    )
    EDA_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA report saved to {EDA_REPORT_PATH}")


def main() -> None:
    """CLI entrypoint for EDA generation."""
    generate_eda_report()


if __name__ == "__main__":
    main()
