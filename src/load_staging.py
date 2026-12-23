"""Memuat CSV Olist ke skema `staging` di PostgreSQL (semua kolom sebagai teks).

Jalankan dari folder proyek:  python -m src.load_staging
"""
import io
import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.db import ROOT, get_engine

FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def load_staging(data_dir: Path, engine) -> dict[str, int]:
    counts = {}
    with engine.begin() as conn:
        conn.execute(text("create schema if not exists staging"))
    for table, filename in FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise SystemExit(f"File tidak ditemukan: {path}")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df.head(0).to_sql(table, engine, schema="staging", if_exists="replace", index=False)
        buf = io.StringIO()
        df.to_csv(buf, index=False, header=False)
        buf.seek(0)
        raw = engine.raw_connection()
        try:
            with raw.cursor() as cur:
                cols = ", ".join(f'"{c}"' for c in df.columns)
                cur.copy_expert(f"COPY staging.{table} ({cols}) FROM STDIN WITH (FORMAT csv)", buf)
            raw.commit()
        finally:
            raw.close()
        counts[table] = len(df)
        print(f"staging.{table}: {len(df):,} baris")
    return counts


if __name__ == "__main__":
    default = ROOT.parent / "olist-sales-analysis" / "data"
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.getenv("OLIST_DATA_DIR", default))
    load_staging(data_dir, get_engine())
